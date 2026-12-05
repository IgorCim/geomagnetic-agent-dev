"""Intent, first-operation protocol, registry diagnostics and canonical file references."""
import json
from pathlib import Path
import pandas as pd
import pytest
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend,response,tool,store


def decision(tools,action='execute',outputs=None):
    return response(calls=[tool('plan_request',tools=tools,action=action,outputs=outputs or ([{'get_statistics':'statistics','plot_components':'chart','export_project':'archive','fetch_many':'table'}[t] for t in tools] if action=='execute' else ['text']))])


def test_executor_chooses_operation_using_full_call_envelopes_not_arguments_only(store):
    backend=Backend([decision(['get_statistics','plot_components']),
        response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['X'])]),
        response(calls=[tool('plot_components',df_descriptor='raw:irt:2024-09-10',components=['X'])]),response('done')])
    result=ac.run_agent('Дай статистику X и один график без новой загрузки.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and len(result['plots'])==1
    assert 'tool_choice' not in backend.requests[1]
    assert backend.requests[1]['response_format']==nf.operation_response_format(None,backend.requests[1]['tools'])
    assert 'tool_choice' not in backend.requests[2] and 'tool_choice' not in backend.requests[3]
    assert result['request_plan']['action']=='execute'


@pytest.mark.parametrize('action',['explain','plan'])
def test_nonexecuting_actions_never_offer_or_run_science_even_if_helpers_selected(store,monkeypatch,action):
    def forbidden(*a,**k):pytest.fail('No execution requested')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    backend=Backend([decision(['fetch_many'],action),response('Сначала выберите даты и станции; это план без запуска.')])
    result=ac.run_agent('Предложи порядок действий, пока ничего не выполняй.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and not result['tool_calls']
    assert [s['function']['name'] for s in backend.requests[1]['tools']]==['plan_request']
    assert 'tool_choice' not in backend.requests[1]


@pytest.mark.parametrize('args',[
    {'tools':['get_statistics'],'action':'execute','outputs':None},
    {'tools':['get_statistics'],'action':'execute','outputs':['unregistered']},
    {'tools':['get_statistics'],'action':'execute','outputs':[]},
    {'tools':None,'action':'execute','outputs':['statistics']}])
def test_invalid_result_contract_is_rejected_without_backend_execution(store,args):
    backend=Backend([response(calls=[tool('plan_request',**args)])])
    result=ac.run_agent('Нужна статистика.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and result['error']=='capability_selection_failed' and len(backend.requests)==1


def test_prohibition_blocks_first_action_before_it_can_be_forced(store):
    backend=Backend([decision(['fetch_many'])])
    result=ac.run_agent('Используй только готовые данные, без загрузки.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and len(backend.requests)==1


def test_schema_recovery_cannot_change_user_intent(store):
    flow=nf.Flow(nf.prepare_contract('Дай медиану X.',store),store)
    flow.select({'tools':['get_statistics'],'action':'execute','outputs':['statistics']},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    with pytest.raises(ValueError,match='cannot change'):
        flow.select({'tools':[],'action':'plan','outputs':['text']},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    flow.select({'tools':['get_statistics'],'answer':'plan'},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.action=='execute' and flow.answer=='facts'


def test_partial_group_keeps_successes_and_reports_unknown_codes_with_real_registry_candidates(store,monkeypatch):
    registry={'IRT':('Irkutsk, Russia',52.17,104.45),'BOU':('Boulder, USA',40.14,254.767),'ABG':('Alibag, India',18.638,72.872)}
    monkeypatch.setattr(ac.loader,'get_available_stations',lambda:registry)
    payload,note=ac._handle_group_stations_by_mlt({'stations':['IRT','BOU','ALG'],'timestamp':'2024-09-10T12:00:00Z','bin_hours':3},store)
    assert payload['ok'] and payload['partial'] and len(payload['stations_mlt'])==2
    error=payload['failed_stations'][0]
    assert error['station_code']=='ALG' and error['error']=='station_not_found'
    assert {'station_code':'ABG','name':'Alibag, India'} in error['candidates']
    assert 'ABG' not in {x['code'] for x in payload['stations_mlt']}  # no silent substitution
    from chat_session import Request,capture_calculation
    entry={'tool':'group_stations_by_mlt','ok':True,'arguments':{'timestamp':'2024-09-10T12:00:00Z'}}
    capture_calculation(entry,entry['tool'],payload)
    assert 'Не обработана станция ALG' in Request('Группы').facts([entry],store)
    complete,_=ac._handle_group_stations_by_mlt({'stations':['IRT','BOU','ABG'],'timestamp':'2024-09-10T12:00:00Z','bin_hours':3},store)
    assert len(complete['stations_mlt'])==3 and not complete.get('partial')


def test_file_context_uses_whole_actual_paths_and_rejects_overwritten_or_stale_sources(store,tmp_path):
    path=tmp_path/('x'*140+'.html');path.write_text('ACTUAL CONTROLLED FILE',encoding='utf-8')
    event={'tool':'plot_components','ok':True,'plot':str(path),'resolved_handles':['raw:irt:2024-09-10']}
    store.conversation.record([event],store)
    data=json.loads(nf.Flow(nf.prepare_contract('Покажи прежний файл.',store),store).context_snapshot())
    assert data['verified_files'][0]['path']==str(path.resolve())
    assert isinstance(data['previous_observations'],dict)
    assert store.conversation.file_context(store,max_chars=20)==[]
    store.get('raw:irt:2024-09-10').loc[0,'X']=999.
    assert not store.conversation.file_context(store)
    store.conversation.record([event],store)
    path.write_text('OVERWRITTEN BY ANOTHER SESSION',encoding='utf-8')
    assert not store.conversation.file_context(store)


def test_native_history_does_not_repeat_session_state(store):
    import gradio_app as ga
    history=[{'role':'user','content':'Ранее просил данные'},{'role':'assistant','content':'Готово'}]
    normal=ga._context_from_history(history,store)
    native=ga._context_from_history(history,store,include_session_state=False)
    assert 'Подтверждённое состояние сессии' in normal
    assert 'Подтверждённое состояние сессии' not in native


@pytest.mark.parametrize('claim',['Архив qa_report.zip готов.','Статистика рассчитана, график готов.'])
def test_ignored_first_operation_does_not_turn_prose_into_success(store,claim):
    backend=Backend([decision(['get_statistics']),response(claim),response(claim),response(claim)])
    result=ac.run_agent('Посчитай статистику X.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and result['error']=='request_incomplete'
    assert not result['tool_calls'] and claim not in result['text']


def test_nominated_export_retries_parameters_and_creates_an_actual_archive(store,monkeypatch,tmp_path):
    import zipfile
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    assert store.workspace.create('qa_fixture')['ok']
    assert store.workspace.save('irt','2024-09-10',store.get('raw:irt:2024-09-10'))['ok']
    backend=Backend([decision(['export_project']),
        response(calls=[tool('export_project',name='qa_fixture',archive_name='qa_report.zip',folders={'Stations':['nonexistent.html']})]),
        response(calls=[tool('export_project',name='qa_fixture',archive_name='qa_report.zip',folders={'Stations':['irt']})]),
        response('Готово')])
    result=ac.run_agent('Экспортируй проект qa_fixture в qa_report.zip.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    events=result['tool_calls']
    assert events[0]['error']=='empty_export_folder' and events[1]['ok']
    assert 'tool_choice' not in backend.requests[1]
    assert backend.requests[1]['response_format']['schema']['properties']['name']=={'const':'export_project'}
    receipt=events[1]['export_result']
    assert Path(receipt['path']).name=='qa_report.zip'
    with zipfile.ZipFile(receipt['path']) as bundle:
        assert bundle.testzip() is None
        assert any(n.startswith('Stations/irt/2024-09-10/') and n.endswith('raw.csv') for n in bundle.namelist())
    assert 'qa_report.zip' in result['text']


def test_explanation_rejects_an_attempted_unoffered_execution(store,monkeypatch):
    monkeypatch.setitem(ac.HANDLERS,'fetch_many',lambda *a,**k:pytest.fail('explanation ran a download'))
    backend=Backend([decision([],action='explain'),response(calls=[tool('fetch_many',stations=['IRT'])]),response('Объяснение без загрузки.')])
    result=ac.run_agent('Объясни, что такое горизонтальное поле.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['tool_calls'][0]['error']=='execution_not_requested'
    assert result['tool_calls'][0]['executed'] is False


def test_context_budget_keeps_paths_complete_without_hashes_or_duplicate_state(store,tmp_path):
    for i in range(12):
        path=tmp_path/(str(i)+'x'*120+'.html');path.write_text(str(i),encoding='utf-8')
        store.conversation.record([{'ok':True,'plot':str(path),'resolved_handles':['raw:irt:2024-09-10']}],store)
    flow=nf.Flow(nf.prepare_contract('Покажи результаты.',store),store)
    text=flow.context_snapshot();data=json.loads(text)
    assert len(text)<=nf.MAX_CONTEXT_CHARS and data['verified_files']
    for row in data['verified_files']:
        assert set(row)=={'kind','path','inputs'} and Path(row['path']).is_file()
    schemas=flow.select({'tools':['get_statistics','plot_components'],'action':'execute','outputs':['statistics']},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)[0]
    assert ac.prompt_budget(ac.SYSTEM_PROMPT,schemas)['est_tokens']<=4000
