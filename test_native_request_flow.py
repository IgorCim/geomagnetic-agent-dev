"""Native-flow integration with controlled replies; not real-model acceptance."""
import copy
import json
from pathlib import Path
import runpy
import pytest
import pandas as pd
import agent_core as ac
import project_store as ps
import native_request_flow as nf

ROOT=Path(__file__).parent


def call(tool_name,**arguments):
    return {'content':'','tool_calls':[{'function':{'name':tool_name,'arguments':arguments}}]}


class Brain(ac.ScriptedBrain):
    def __init__(self,*replies): super().__init__(replies);self.requests=[]
    def chat(self,messages,tools):
        self.requests.append(copy.deepcopy(dict(messages=messages,tools=tools)))
        return super().chat(messages,tools)


@pytest.fixture
def native(monkeypatch,tmp_path):
    monkeypatch.setenv('GEOMAG_REQUEST_FLOW','native')
    monkeypatch.setattr(ac.plotter,'DEFAULT_OUTPUT_DIR',tmp_path/'plots')
    return ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'projects'))


def seed(store,station='irt',day='2024-09-10'):
    handle='raw:'+station+':'+day
    frame=pd.DataFrame(dict(timestamp=pd.date_range(day,periods=4,freq='min',tz='UTC'),
                            X=[10.,20.,30.,40.],Y=[-4.,-2.,0.,float('nan')],Z=[2.,3.,4.,5.]))
    frame.attrs['source']='EXPLICIT UNIT TEST FIXTURE'
    store.put(handle,frame)
    store.conversation.record([dict(tool='fetch_observatory_data',ok=True,frame_handle=handle)],store)
    return handle


def choose(*tools,answer='facts'):return call('plan_request',tools=list(tools),answer=answer)


def test_native_does_not_invoke_old_selector_or_classifier(native,monkeypatch):
    for name in ('understand_request','select_tools_for_query'):
        monkeypatch.setattr(ac,name,lambda *a,**k:pytest.fail('old interpretation path ran'))
    brain=Brain(choose(answer='plan'),{'content':'TEST FIXTURE: a research plan, no execution.'})
    result=ac.run_agent('Предложи план исследования, пока ничего не скачивай.',brain=brain,store=native,verbose=False)
    assert result['ok'] and result['text'].startswith('TEST FIXTURE')
    assert not result['tool_calls']
    assert [s['function']['name'] for s in brain.requests[0]['tools']]==['plan_request']


@pytest.mark.parametrize('ending',['новый график не нужен.','графики не нужны.','картинки не нужны.','нужны только числа.'])
def test_natural_statistics_without_graph_has_no_invented_obligation(native,ending):
    h=seed(native)
    query='Данные оставь те же. Теперь нужны минимум, максимум и медиана Y. Повторно ничего не скачивай; '+ending
    brain=Brain(choose('get_statistics','calculate_baseline','plot_components'),
                call('get_statistics',df_descriptor=h,components=['Y']),{'content':'Непроверенная вольная версия.'})
    result=ac.run_agent(query,brain=brain,store=native,verbose=False)
    assert result['ok'] and not result['plots']
    assert 'медиана: -2.0' in result['text'] and 'Непроверенная' not in result['text']
    assert [c['tool'] for c in result['tool_calls']]==['get_statistics']
    assert result['request_plan']['discovery_calls'][0]['tool']=='plan_request'
    assert all(len([m for m in r['messages'] if m['role']=='user'])==1 and [m for m in r['messages'] if m['role']=='user'][0]['content']==query for r in brain.requests)
    assert all('components=' not in [m for m in r['messages'] if m['role']=='user'][0]['content'] for r in brain.requests)


def test_selected_helpers_are_not_required_but_empty_evidence_is_not_success(native):
    seed(native)
    brain=Brain(choose('get_statistics','calculate_baseline'),{'content':'Статистика готова.'})
    result=ac.run_agent('Мне нужны числа Y.',brain=brain,store=native,verbose=False)
    assert not result['ok'] and result['error']=='request_incomplete'
    assert 'Статистика готова' not in result['text']


def test_mlt_facts_keep_codes_utc_hours_and_bins_without_nickname_rewriting(native,monkeypatch):
    monkeypatch.setattr(ac,'_handle_get_station_geomagnetic_coords',lambda args,store:(dict(geo_lon=104.45 if args['station_code']=='IRT' else -105.23),'UNIT FIXTURE coordinates'))
    query='Определи магнитное местное время для IRT и BOU на 11 сентября 2024 года, 09:00 UTC, и раздели станции по двухчасовым секторам MLT. Земные измерения и графики не нужны.'
    brain=Brain(choose('calculate_mlt','group_stations_by_mlt'),
        call('calculate_mlt',station_code='IRT',timestamp='2024-09-11T09:00:00Z'),
        call('calculate_mlt',station_code='BOU',timestamp='2024-09-11T09:00:00Z'),
        call('group_stations_by_mlt',stations=['IRT','BOU'],timestamp='2024-09-11T09:00:00Z',bin_hours=2),
        {'content':'BOU (Борок). Значений не будет.'})
    result=ac.run_agent(query,brain=brain,store=native,verbose=False)
    assert result['ok'],result
    assert 'MLT IRT:' in result['text'] and 'MLT BOU:' in result['text']
    assert '2024-09-11T09:00:00Z' in result['text'] and 'ширина 2 h' in result['text']
    assert 'Борок' not in result['text'] and 'сектор:' in result['text']
    assert not result['plots'] and not any(e['tool'].startswith('fetch') for e in result['tool_calls'])


def test_explicit_required_tool_is_still_enforced_without_forging_user_messages(native):
    seed(native)
    query='Вызови plot_components для raw:irt:2024-09-10, components=["Y"].'
    brain=Brain(choose('plot_components'),{'content':'Готово.'},{'content':'Готово.'},{'content':'Готово.'})
    result=ac.run_agent(query,brain=brain,store=native,max_rounds=5,verbose=False)
    assert not result['ok'] and 'plot_components' in result['text']
    assert all(len([m for m in r['messages'] if m['role']=='user'])==1 and [m for m in r['messages'] if m['role']=='user'][0]['content']==query for r in brain.requests)
    assert any('explicit_request_checker' in str(r['messages']) for r in brain.requests)


def test_download_ban_applies_to_direct_and_composite_tools(native):
    request=nf.prepare_contract('Используй прежние данные без повторной загрузки.',native)
    flow=nf.Flow(request)
    schemas,_=flow.select(dict(tools=['fetch_observatory_data','fetch_many','calculate_eej_index','get_statistics'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    names={s['function']['name'] for s in schemas}
    assert not names & {'fetch_observatory_data','fetch_many','calculate_eej_index'}
    assert request.check_call('fetch_observatory_data',dict(station_code='IRT'),native)
    assert request.check_call('process_matrix_batch',{},native)


@pytest.mark.parametrize('arguments',[
    dict(tools=['unknown'],answer='facts'),dict(tools=['get_statistics'],answer='compute'),
    dict(tools=['get_statistics'],answer='facts',required=['plot_components']),
    dict(tools=['get_statistics']*9,answer='facts')])
def test_untrusted_selection_cannot_change_requirements_or_execute_handlers(native,arguments):
    flow=nf.Flow(nf.prepare_contract('Числа без загрузки.',native))
    with pytest.raises(ValueError):flow.select(arguments,ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.revisions==0 and not flow.offered


def test_unknown_frame_is_refused_before_model_and_after_it_other_query_works(native):
    brain=Brain()
    result=ac.run_agent('Получи статистику H из raw:zzz:1900-01-01. Не загружай данные.',brain=brain,store=native,verbose=False)
    assert not result['ok'] and 'unknown_frame' in result['text'] and brain.calls==0
    h=seed(native)
    recovered=ac.run_agent('Теперь получи медиану Y из raw:irt:2024-09-10 без загрузки.',
        brain=Brain(choose('get_statistics'),call('get_statistics',df_descriptor=h,components=['Y']),{'content':'ok'}),store=native,verbose=False)
    assert recovered['ok'] and 'медиана: -2.0' in recovered['text']


def test_wrong_station_component_date_and_expression_remain_blocked(native):
    h=seed(native);seed(native,'bou')
    contract=nf.prepare_contract("Получи get_statistics из raw:irt:2024-09-10, components=['Y']. Не загружай данные.",native)
    assert contract.check_call('get_statistics',dict(df_descriptor='raw:bou:2024-09-10',components=['Y']),native)
    assert contract.check_call('get_statistics',dict(df_descriptor=h,components=['X']),native)
    assert contract.check_call('get_statistics',dict(df_descriptor='raw:irt:2024-09-11',components=['Y']),native)
    formula=nf.prepare_contract('Вычисли выражение X.__class__ для raw:irt:2024-09-10 через evaluate_custom_formula.',native)
    assert formula.check_call('evaluate_custom_formula',dict(df_descriptor=h,formula='X+1'),native)
    payload,_=ac.HANDLERS['evaluate_custom_formula'](dict(df_descriptor=h,formula='X.__class__'),native)
    assert ac.is_error(payload)


def test_unoffered_call_is_not_executed_then_real_schema_can_be_used(native):
    h=seed(native)
    brain=Brain(call('get_statistics',df_descriptor=h,components=['Y']),call('get_statistics',df_descriptor=h,components=['Y']),{'content':'TEST FIXTURE explanation'})
    result=ac.run_agent('Получи медиану Y из той же таблицы.',brain=brain,store=native,verbose=False)
    first=result['tool_calls'][0]
    assert first['executed'] is False and first['error']=='capability_schema_added'
    assert result['tool_calls'][1]['ok']
    assert 'get_statistics' in [s['function']['name'] for s in brain.requests[1]['tools']]


def test_native_schema_stays_bounded_and_reuses_unchanged_catalogue(native):
    schema=nf.discovery_schema()
    assert ac.prompt_budget(ac.SYSTEM_PROMPT,[schema])['est_tokens']<4000
    assert set(schema['function']['parameters']['properties'])=={'tools','action','outputs'}
    assert all(purpose in schema['function']['description'] for purpose in nf.registry.CAPABILITIES.values())
    flow=nf.Flow(nf.prepare_contract('Получить числа.',native))
    for _ in range(nf.MAX_REVISIONS):flow.select(dict(tools=['get_statistics'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.revisions==1
    for name in ('plot_components','calculate_baseline','calculate_local_time'):
        flow.add(name,ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    with pytest.raises(ValueError):flow.add('calculate_mlt',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)


def test_explaining_named_api_does_not_require_executing_it(native):
    c=nf.prepare_contract('Объясни, что делает calculate_baseline. Данные не загружай.',native)
    assert not c.required_operations and not c.missing([],native)



def test_multiple_targets_and_actual_frame_coverage_remain_bound(native):
    seed(native);seed(native,'bou');seed(native,'nvs');seed(native,'irt','2024-09-13')
    request=nf.prepare_contract('Сопоставь IRT и BOU за 10 и 11 сентября 2024 года.',native)
    assert request.allowed_stations==('bou','irt')
    assert request.check_call('get_statistics',dict(df_descriptor='raw:nvs:2024-09-10',components=['X']),native)
    assert request.check_call('get_statistics',dict(df_descriptor='raw:irt:2024-09-13',components=['X']),native)
    assert request.check_call('fetch_many',dict(stations=['IRT','NVS'],start_date='2024-09-10'),native)
    assert request.check_call('get_statistics',dict(df_descriptor='raw:bou:2024-09-10',components=['X']),native) is None


def test_human_written_utc_is_enforced_without_demanding_measurements(native):
    request=nf.prepare_contract('Определи MLT для IRT и BOU на 11 сентября 2024 года, 09:00 UTC. Графики не нужны.',native)
    assert request.utc_instant=='2024-09-11T09:00:00Z'
    assert request.check_call('calculate_mlt',dict(station_code='IRT',timestamp='2024-09-11T10:00:00Z'),native)
    assert request.check_call('calculate_mlt',dict(station_code='IRT',timestamp='2024-09-11T09:00:00Z'),native) is None
    assert not request.missing([],native)


@pytest.mark.parametrize('query',['Посчитай H за 31 февраля 2024 года.','Определи MLT для IRT на 11 сентября 2024 года, 29:00 UTC.'])
def test_impossible_calendar_or_time_is_clarified_without_model(native,query):
    brain=Brain()
    result=ac.run_agent(query,brain=brain,store=native,verbose=False)
    assert result['stop_reason']=='clarification' and not brain.calls



def test_gradio_uses_native_flow_and_reuses_one_contract(native,monkeypatch):
    import gradio_app as ga
    h=seed(native)
    monkeypatch.setattr(ac,'understand_request',lambda *a,**k:pytest.fail('legacy classifier in Gradio'))
    monkeypatch.setattr(ac,'run_bound_statistics',lambda *a,**k:pytest.fail('keyword shortcut in native Gradio'))
    brain=Brain(choose('get_statistics'),call('get_statistics',df_descriptor=h,components=['Y']),{'content':'TEST FIXTURE wrong prose'})
    query='Теперь нужна медиана Y из прежних данных. Не скачивай ничего; графики не нужны.'
    response=ga.make_chat_handler(brain)(query,[],[],native)
    text=response[0][-1]['content']
    assert 'медиана: -2.0' in text and 'wrong prose' not in text
    assert all([m for m in r['messages'] if m['role']=='user'][0]['content']==query for r in brain.requests)
    assert all('components=' not in [m for m in r['messages'] if m['role']=='user'][0]['content'] for r in brain.requests)


def test_two_native_sessions_do_not_share_handles(native,tmp_path):
    h=seed(native)
    other=ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'other'))
    brain=Brain()
    result=ac.run_agent('Получи медиану Y из raw:irt:2024-09-10 без загрузки.',brain=brain,store=other,verbose=False)
    assert not result['ok'] and 'unknown_frame' in result['text'] and not brain.calls
    assert native.get(h) is not None and other.get(h) is None


def test_folder_requirements_and_escape_checks_are_preserved(native):
    request=nf.prepare_contract('Экспортируй проект. В папку "1" положи график. В папку "2" положи график.',native)
    assert request.check_call('export_project',{},native)
    assert request.check_call('export_project',dict(folders={'1':['x.html']}),native)
    assert request.check_call('export_project',dict(folders={'1':['x.html'],'2':['y.html']}),native) is None



def test_discovery_is_separate_from_science_budget_and_empty_session(native):
    h=seed(native)
    brain=Brain(choose('get_statistics'),call('get_statistics',df_descriptor=h,components=['Y']),{'content':'ok'})
    result=ac.run_agent('Дай медиану Y из тех же данных.',brain=brain,store=native,max_tool_calls=1,verbose=False)
    assert result['ok'] and len(result['tool_calls'])==1
    assert len(result['request_plan']['discovery_calls'])==1
    empty=ac.FrameStore(workspace=ps.Workspace(root=Path(native.workspace.root)/'empty'))
    result=ac.run_agent('Используй только готовые данные, если данных нет, сообщи.',
                        brain=Brain(choose('get_statistics'),{'content':'В сессии нет данных.'}),store=empty,verbose=False)
    assert not result['tool_calls'] and not result['ok']


def test_discovery_and_science_in_same_packet_cannot_execute_unseen_schema(native):
    h=seed(native)
    combined=choose('get_statistics')
    combined['tool_calls'].extend(call('get_statistics',df_descriptor=h,components=['Y'])['tool_calls'])
    brain=Brain(combined,call('get_statistics',df_descriptor=h,components=['Y']),{'content':'ok'})
    result=ac.run_agent('Получи медиану Y.',brain=brain,store=native,verbose=False)
    assert result['tool_calls'][0]['executed'] is False
    assert result['tool_calls'][0]['error']=='capability_schema_added'
    assert result['tool_calls'][1]['ok']



def test_discovery_reports_only_actual_session_handles_and_hides_login(native,tmp_path,monkeypatch):
    h=seed(native);native.supermag_logon='UNIT_SECRET_DO_NOT_EXPOSE'
    flow=nf.Flow(nf.prepare_contract('Используй данные первого дня.',native),native)
    _,result=flow.select(dict(tools=['get_statistics'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert result['available_handles']==[h]
    assert result['confirmed_date']=='2024-09-10' and result['date_reference']==h
    assert result['resolved_reference'] is None  # calendar anchor is not a forced input table
    assert result['source_access']['supermag_logon_configured'] is True
    assert 'UNIT_SECRET' not in json.dumps(result)
    empty=ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'separate'))
    flow=nf.Flow(nf.prepare_contract('Дай среднее H.',empty),empty)
    _,result=flow.select(dict(tools=['get_statistics'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert result['available_handles']==[] and result['resolved_reference'] is None



def test_calendar_reference_does_not_force_ground_table_for_solar_wind(native):
    h=seed(native)
    request=nf.prepare_contract('Получить OMNI за первый день.',native)
    flow=nf.Flow(request,native)
    _,result=flow.select(dict(tools=['fetch_solar_wind'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert result['confirmed_date']=='2024-09-10' and result['date_reference']==h
    assert request.handle is None
    assert request.check_call('fetch_solar_wind',dict(start_date='2024-09-10',end_date='2024-09-10'),native) is None



def test_forbidden_schema_is_never_falsely_announced_as_added(native):
    flow=nf.Flow(nf.prepare_contract('Без повторной загрузки.',native),native)
    schemas,result=flow.add('get_noaa_space_weather_context',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert 'get_noaa_space_weather_context' not in flow.offered
    assert result['blocked_by_download_policy']==['get_noaa_space_weather_context']
    assert flow.answer is None



def test_multi_component_text_does_not_bind_every_operation_to_last_statistic(native):
    h=seed(native)
    request=nf.prepare_contract('Дай минимум X, максимум Y и медиану Z из тех же данных.',native)
    assert not request.components
    for component in ('X','Y','Z'):
        assert request.check_call('get_statistics',dict(df_descriptor=h,components=[component]),native) is None


def test_requested_derived_quantity_is_not_rejected_as_wrong_raw_component(native):
    h=seed(native)
    query='Дай медиану скорости изменения H из raw:irt:2024-09-10.'
    brain=Brain(choose('calculate_derived_math','get_statistics'),
                call('calculate_derived_math',df_descriptor=h,component='H',metric='dH_dt'),
                call('get_statistics',df_descriptor='math:irt:2024-09-10',components=['DH_DT']),{'content':'ok'})
    result=ac.run_agent(query,brain=brain,store=native,verbose=False)
    assert result['ok'],result
    assert 'DH_DT' in result['text']
    assert not any(e.get('error')=='request_mismatch' for e in result['tool_calls'])



def test_actual_expression_refusal_is_reported_without_inventing_an_unmet_calculation(native):
    h=seed(native)
    brain=Brain(choose('evaluate_custom_formula'),call('evaluate_custom_formula',df_descriptor=h,formula='X.__class__'),{'content':'TEST FIXTURE attempted misleading prose'})
    result=ac.run_agent('Проверь выражение X.__class__ на этих данных. Если оно недопустимо, объясни причину.',brain=brain,store=native,verbose=False)
    assert result['error']=='operation_refused'
    assert 'Инструмент вернул отказ' in result['text']
    assert 'Не выполнено:' not in result['text'] and 'misleading prose' not in result['text']
    assert any('X.__class__' in str(c.get('arguments')) and c.get('ok') is False for c in result['tool_calls'])



def test_native_project_operations_have_factual_delivery_without_fake_requirements(native):
    brain=Brain(choose('create_project','list_projects'),call('create_project',name='native_fixture'),call('list_projects'),{'content':'unverified prose'})
    result=ac.run_agent('Создай проект native_fixture и перечисли существующие проекты.',brain=brain,store=native,verbose=False)
    assert result['ok'] and 'native_fixture' in result['text']
    assert 'Подтверждённых результатов для этого запроса нет' not in result['text']
    assert 'Available capabilities' not in result['text']



@pytest.mark.parametrize('query',['Создай проект IRT и используй прежние измерения.','Покажи XYZ из прежних измерений.'])
def test_project_names_and_ambiguous_abbreviations_do_not_create_false_station_bindings(native,query):
    h=seed(native,'bou')
    contract=nf.prepare_contract(query,native)
    assert not contract.allowed_stations and contract.station is None
    assert contract.check_call('plot_components',dict(df_descriptor=h,components=['X','Y','Z']),native) is None


def test_explicit_station_roles_still_bind_unknown_codes_and_multiple_targets(native):
    contract=nf.prepare_contract('Загрузи INTERMAGNET IRT и BOU за 10 сентября 2024 года.',native)
    assert contract.allowed_stations==('bou','irt')
    assert contract.check_call('fetch_observatory_data',dict(station_code='NVS',start_date='2024-09-10'),native)
    invalid=nf.prepare_contract('Загрузи станцию ZZZ за 10 сентября 2024 года.',native)
    assert invalid.allowed_stations==('zzz',)
    assert invalid.check_call('fetch_observatory_data',dict(station_code='IRT',start_date='2024-09-10'),native)


def test_previous_numbers_enter_bounded_context_from_tool_records_not_assistant_prose(native):
    h=seed(native)
    first=ac.run_agent('Дай медиану Y.',brain=Brain(choose('get_statistics'),call('get_statistics',df_descriptor=h,components=['Y']),{'content':'UNTRUSTED 999999'}),store=native,verbose=False)
    native.conversation.record(first['tool_calls'],native)
    brain=Brain({'content':'TEST FIXTURE explanation without recomputation'})
    result=ac.run_agent('Объясни полученное, новых действий не выполняй.',brain=brain,store=native,verbose=False)
    received='\n'.join(m['content'] for m in brain.requests[0]['messages'] if m['role']=='assistant')
    assert '-2.0' in received and h in received and 'UNTRUSTED 999999' not in received
    assert not result['tool_calls']
    assert result['request_plan']['session_context_chars']<=nf.MAX_CONTEXT_CHARS



@pytest.mark.parametrize('name',['IRT_2024-09-10','"IRT_2024-09-10"'])
def test_calendar_inside_project_name_is_not_a_measurement_period(native,name):
    h=seed(native,'bou','2024-09-11')
    request=nf.prepare_contract('Создай проект '+name+' и построй график из прежних данных.',native)
    assert not request.allowed_dates and request.date is None
    assert request.check_call('plot_components',dict(df_descriptor=h,components=['X']),native) is None


def test_double_quoted_components_and_iso_timestamp_literals_are_preserved(native):
    h=seed(native)
    request=nf.prepare_contract('Вызови get_statistics для raw:irt:2024-09-10, components=["Y"].',native)
    assert request.components==('Y',) and not request.clarification
    assert request.check_call('get_statistics',dict(df_descriptor=h,components=['X']),native)
    request=nf.prepare_contract('Вызови calculate_mlt для IRT, timestamp="2024-09-11T09:00:00Z".',native)
    assert request.utc_instant=='2024-09-11T09:00:00+00:00'
    assert request.check_call('calculate_mlt',dict(station_code='IRT',timestamp='2024-09-11T10:00:00Z'),native)


def test_project_metadata_cannot_create_or_remove_a_real_effect_ban(native):
    request=nf.prepare_contract('Создай проект «не загружай» и загрузи INTERMAGNET IRT за 2024-09-10.',native)
    assert request.no_fetch is False
    request=nf.prepare_contract('В этом проекте не загружай данные и не вызывай calculate_derived_components.',native)
    assert request.no_fetch is True and request.no_derive is True



def test_explicit_empty_session_login_overrides_notebook_environment(native,monkeypatch):
    monkeypatch.setenv('SUPERMAG_LOGON','PRIVATE_NOTEBOOK_LOGIN')
    native.supermag_logon=''
    flow=nf.Flow(nf.prepare_contract('Покажи индексы SML.',native),native)
    _,result=flow.select(dict(tools=['fetch_supermag_data'],answer='facts'),ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert result['source_access']['supermag_logon_configured'] is False
    assert 'PRIVATE_NOTEBOOK_LOGIN' not in json.dumps(result)



def test_explicit_H_only_calculation_does_not_require_unrequested_D_and_I(native):
    h=seed(native)
    brain=Brain(choose('calculate_derived_components'),call('calculate_derived_components',df_descriptor=h,components=['H']),{'content':'ok'})
    result=ac.run_agent('Вызови calculate_derived_components для raw:irt:2024-09-10, components=["H"].',brain=brain,store=native,verbose=False)
    assert result['ok'],result
    assert result['tool_calls'][0]['calculation']['computed']==['H']
    assert 'рассчитать H/D/I' not in result['text']


@pytest.mark.parametrize('query',[
    'Как получить медиану через get_statistics? Объясни порядок действий, пока ничего не выполняй.',
    'Используй проект get_statistics и объясни, как продолжить исследование; пока без вычислений.',
])
def test_api_mention_in_a_question_or_project_is_not_an_execution_command(native,query):
    request=nf.prepare_contract(query,native)
    assert not request.required_operations
    brain=Brain(choose(answer='explanation'),{'content':'TEST FIXTURE: explanation, no execution requested.'})
    result=ac.run_agent(query,brain=brain,store=native,verbose=False)
    assert result['ok'] and not result['tool_calls']
    assert result['text'].startswith('TEST FIXTURE')
