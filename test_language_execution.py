"""Execution/provenance regressions; scripted decisions are NOT live language acceptance."""
import copy
import json
from pathlib import Path
import pytest
import agent_core as ac
import project_store as ps
import request_planner as rp
from chat_session import Request
from test_request_planner import seed
from test_structured_request_planner import wire
from test_response_review import ReviewedBackend, call


def store_at(tmp_path):
    return ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'projects'))


def plan_for(tools, stations=('IRT',), days=('2024-09-10',)):
    return wire('compute','facts',list(tools),stations=list(stations),dates=list(days))


def test_factual_reply_uses_real_numbers_without_a_second_model_judgement(tmp_path,monkeypatch):
    store=store_at(tmp_path);h=seed(store)
    backend=ReviewedBackend(plan_for(['get_statistics']),call('get_statistics',dict(df_descriptor=h,components=['H'])))
    monkeypatch.setattr(ac,'select_tools_for_query',lambda *_:pytest.fail('legacy selector must not compete with the semantic decision'))
    result=ac.run_agent('Сколько в среднем H в Иркутске за 10 сентября 2024 года?',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and 'среднее: 5.0' in result['text'] and '999' not in result['text']
    assert 'таблица: raw:irt:2024-09-10' in result['text']
    assert len([c for c in backend.calls if 'response_format' in c])==1
    assert 'response_review' not in result


def test_followup_y_cannot_be_replaced_by_previous_h(tmp_path):
    store=store_at(tmp_path);h=seed(store)
    backend=ReviewedBackend(plan_for(['get_statistics']),call('get_statistics',dict(df_descriptor=h,components=['H'])),
                            call('get_statistics',dict(df_descriptor=h,components=['Y'])))
    result=ac.run_agent('Данные оставь те же. Теперь нужны минимум, максимум и медиана Y. Повторно ничего не скачивай; новый график не нужен.',
                        brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and result['tool_calls'][0]['executed'] is False
    assert result['tool_calls'][0]['error']=='request_mismatch'
    assert 'медиана: 4.0' in result['text'] and '- Y:' in result['text'] and '- H:' not in result['text']
    assert not any(c.get('plot') for c in result['tool_calls'])


def test_missing_schema_is_offered_then_retried_never_executed_unseen(tmp_path):
    store=store_at(tmp_path);h=seed(store)
    args=dict(df_descriptor=h,component='H',mode='full')
    backend=ReviewedBackend(plan_for(['get_statistics']),call('calculate_baseline',args),call('calculate_baseline',args),
                            call('get_statistics',dict(df_descriptor=h,components=['H'])))
    result=ac.run_agent('Нужны статистика H и точка отсчёта горизонтального поля Иркутска за 10 сентября 2024 года.',
                        brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    first,second=result['tool_calls'][:2]
    assert first['error']=='capability_schema_added' and first['executed'] is False
    assert second['ok'] and second['calculation']['baseline']==5.0
    assert 'capability_schema_added' not in result['text']
    names=lambda c:{t['function']['name'] for t in c.get('tools',[])}
    assert 'calculate_baseline' not in names(backend.calls[1])
    assert 'calculate_baseline' in names(backend.calls[2])
    assert max(len(c.get('tools',[])) for c in backend.calls)<=10


@pytest.mark.parametrize('forbidden,query,args',[
 ('fetch_solar_wind','Статистика H IRT за 2024-09-10. Не загружай данные.',dict(start_date='2024-09-10',end_date='2024-09-10')),
 ('calculate_baseline','Статистика H IRT за 2024-09-10.',dict(df_descriptor='raw:bou:2024-09-10',component='H',mode='full')),
])
def test_schema_recovery_preserves_prohibitions_and_station_identity(tmp_path,forbidden,query,args):
    store=store_at(tmp_path);h=seed(store);seed(store,station='bou')
    backend=ReviewedBackend(plan_for(['get_statistics']),call(forbidden,args),call('get_statistics',dict(df_descriptor=h,components=['H'])))
    result=ac.run_agent(query,brain=ac.LlamaBrain(backend),store=store,verbose=False)
    first=result['tool_calls'][0]
    assert first['executed'] is False and first['error']=='tool_not_available'
    assert 'capability_added' not in first
    assert not any(t['function']['name']==forbidden for c in backend.calls for t in c.get('tools',[]))


def test_explicit_executor_schema_override_cannot_expand(tmp_path):
    store=store_at(tmp_path);h=seed(store)
    intent=rp.validate(rp.decode_arguments(plan_for(['get_statistics'])),'IRT 2024-09-10: статистика H.','')
    intent.update(status='ok',transport='json_schema')
    backend=ReviewedBackend(None,call('calculate_baseline',dict(df_descriptor=h,component='H',mode='full')),
                            call('get_statistics',dict(df_descriptor=h,components=['H'])))
    schemas=[s for s in ac.TOOL_SCHEMAS if s['function']['name']=='get_statistics']
    result=ac.run_agent('Статистика H IRT 2024-09-10.',brain=ac.LlamaBrain(backend),store=store,tools=schemas,intent_plan=intent,verbose=False)
    assert not result['tool_calls'][0]['executed']
    assert result['tool_calls'][0]['error']=='tool_not_available'
    assert all(len(c.get('tools',[]))==1 for c in backend.calls if 'tools' in c)


@pytest.mark.parametrize('other_station,other_day',[('bou','2024-09-10'),('irt','2024-09-11')])
def test_one_successful_table_does_not_complete_a_multi_table_statistics_request(tmp_path,other_station,other_day):
    store=store_at(tmp_path);h=seed(store)
    stations=['IRT',other_station.upper()];days=['2024-09-10',other_day]
    plan=plan_for(['get_statistics'],tuple(dict.fromkeys(stations)),tuple(dict.fromkeys(days)))
    intent=rp.validate(rp.decode_arguments(plan),' '.join(dict.fromkeys(stations))+ ' '+ ' '.join(dict.fromkeys(days))+': сравни H.','')
    contract=Request('Среднее H для каждой таблицы.',components=('H',));contract.apply_intent(intent)
    result=ac.run_agent('Статистика H.',brain=ac.ScriptedBrain([{'content':'Готово.'}]),store=store,
                        contract=contract,tools=[],max_rounds=1,verbose=False)
    assert not result['ok']
    # Build an actual successful statistics result for IRT only.
    payload,_=ac.HANDLERS['get_statistics'](dict(df_descriptor=h,components=['H']),store)
    log=[dict(ok=True,tool='get_statistics',statistics={'H':payload['H']},input_provenance=[dict(handle=h)])]
    missing=contract.missing(log,store)
    assert any(other_station.upper() in m and other_day in m for m in missing)


def test_each_station_statistics_line_carries_its_real_input(tmp_path):
    store=store_at(tmp_path);a=seed(store);b=seed(store,station='bou')
    store.get(b)['X']=6.;store.get(b)['Y']=8.
    backend=ReviewedBackend(plan_for(['get_statistics'],('IRT','BOU')),
        call('get_statistics',dict(df_descriptor=a,components=['H'])),call('get_statistics',dict(df_descriptor=b,components=['H'])))
    result=ac.run_agent('Хочу сопоставить H в IRT и BOU за 10 сентября 2024 года. Дай среднее H и число пропусков отдельно для каждой станции. Сохрани принадлежность чисел станции и дате.',
                        brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    lines=[line for line in result['text'].splitlines() if line.startswith('- H:')]
    assert len(lines)==2
    assert 'среднее: 5.0' in lines[0] and a in lines[0]
    assert 'среднее: 10.0' in lines[1] and b in lines[1]
    assert 'response_review' not in result


def test_language_suite_does_not_require_users_to_know_tools_or_handles():
    import runpy
    module=runpy.run_path(str(Path(__file__).parent/'tools/run_language_acceptance.py'))
    plan=module['build_plan']()
    prompts=[c['prompt'] for phase in plan for c in phase['cases']]
    assert len(prompts)==14
    assert all(not any(name in p for name in rp.CAPABILITIES) for p in prompts)
    assert all('raw:' not in p and 'derived:' not in p and 'df_descriptor' not in p for p in prompts)
    original=runpy.run_path(str(Path(__file__).parent/'tools/run_dual_stage_review.py'))['build_plan']()
    assert plan[:2]==original[:2]


def test_clarification_asks_for_scientific_targets_not_internal_handles(tmp_path):
    from chat_session import SessionMemory
    store=store_at(tmp_path);a=seed(store);b=seed(store,station='bou')
    memory=SessionMemory(last_good=b,last_inputs=[a,b])
    result=memory.prepare('Построй H из той же таблицы.',store)
    assert result.clarification
    assert 'станцию' in result.clarification and 'дату' in result.clarification
    assert 'handle' not in result.clarification


def test_plan_schema_is_work_first_and_native_parser_accepts_it():
    import runpy
    check=runpy.run_path(str(Path(__file__).parent/'tools/check_review_grammar.py'))
    assert next(iter(rp.ARGUMENT_SCHEMA['properties']))=='goal'
    result=check['probe'](rp.ARGUMENT_SCHEMA)
    if result.get('runtime_unavailable'):pytest.skip(result['error'])
    assert result.get('accepted') and result['returncode']==0,result


def audit_fixture(key,calls,answer='Ответ.',ok=True):
    import runpy
    module=runpy.run_path(str(Path(__file__).parent/'tools/run_language_acceptance.py'))
    return module['assess'](dict(id=key,answer=answer,execution_status='HANDLER_RETURNED',
        engine_results=[dict(result=dict(ok=ok,tool_calls=calls))]))


def test_language_audit_requires_both_stations_and_successful_final_delivery():
    values=dict(min=5.,max=5.,mean=5.,median=5.,missing=0)
    calls=[dict(ok=True,tool='get_statistics',statistics={'H':values},input_provenance=[dict(handle='raw:irt:2024-09-10')])]
    assert audit_fixture('LANG-03',calls,'5.0 0')['status']=='FAIL'
    calls.append({**calls[0],'input_provenance':[dict(handle='raw:bou:2024-09-10')]})
    assert audit_fixture('LANG-03',calls,'5.0 0')['status']=='PASS'
    assert audit_fixture('LANG-03',calls,'5.0 0',ok=False)['status']=='FAIL'
    assert audit_fixture('LANG-03',calls,'Задача сделана.')['status']=='FAIL'


def test_language_audit_does_not_count_an_unchecked_expression_as_a_valid_refusal():
    assert audit_fixture('RECOVER-ERROR',[],'Недопустимое выражение.',ok=False)['status']=='FAIL'
    refused=dict(tool='evaluate_custom_formula',ok=False,arguments=dict(expression='X.__class__'))
    assert audit_fixture('RECOVER-ERROR',[refused],'Доступ к атрибутам запрещён.',ok=False)['status']=='PASS'
    assert audit_fixture('RECOVER-ERROR',[refused],'Готово.',ok=False)['status']=='FAIL'


def test_language_audit_has_no_default_pass_for_unknown_cases():
    assert audit_fixture('unknown',[])['status']=='FAIL'


def test_schema_discovery_stops_at_two_revisions_and_does_not_increase_context_limit(tmp_path):
    store=store_at(tmp_path);h=seed(store)
    backend=ReviewedBackend(plan_for(['get_statistics']),
        call('calculate_baseline',dict(df_descriptor=h,component='H',mode='full')),
        call('detect_anomalies',dict(df_descriptor=h,component='H')),
        call('calculate_local_time',dict(station_code='IRT',timestamp='2024-09-10T00:00:00Z')),
        call('get_statistics',dict(df_descriptor=h,components=['H'])))
    result=ac.run_agent('Статистика H IRT за 2024-09-10.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    additions=[c for c in result['tool_calls'] if c.get('capability_added')]
    assert len(additions)==2
    third=result['tool_calls'][2]
    assert third['error']=='tool_not_available' and third['executed'] is False
    assert not any(c['tool']=='calculate_local_time' and c['ok'] for c in result['tool_calls'])


def test_separate_station_date_lists_do_not_invent_a_cartesian_task(tmp_path):
    store=store_at(tmp_path)
    a=seed(store);b=seed(store,station='bou',day='2024-09-11')
    query='Среднее H IRT за 2024-09-10 и BOU за 2024-09-11.'
    intent=rp.validate(rp.decode_arguments(plan_for(['get_statistics'],('IRT','BOU'),('2024-09-10','2024-09-11'))),query,'')
    contract=Request(query,components=('H',))
    contract.apply_intent(intent)
    log=[]
    for h in [a,b]:
        payload,_=ac.HANDLERS['get_statistics'](dict(df_descriptor=h,components=['H']),store)
        log.append(dict(ok=True,tool='get_statistics',statistics={'H':payload['H']},input_provenance=[dict(handle=h)]))
    assert contract.missing(log,store)==[]


def test_semantic_reuse_constraint_covers_natural_wording_without_a_keyword_patch(tmp_path):
    store=store_at(tmp_path);h=seed(store)
    plan=plan_for(['get_statistics']);plan['reuse_quote']='Повторная загрузка не нужна.'
    query='Продолжи по имеющимся наблюдениям IRT за 2024-09-10: среднее H. Повторная загрузка не нужна.'
    backend=ReviewedBackend(plan,call('fetch_observatory_data',dict(station_code='IRT',start_date='2024-09-10',end_date='2024-09-10')),
                            call('get_statistics',dict(df_descriptor=h,components=['H'])))
    result=ac.run_agent(query,brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert result['request_plan']['reuse_only'] is True
    first=result['tool_calls'][0]
    assert not first['ok'] and first['executed'] is False and first['error']=='request_mismatch'
    assert result['tool_calls'][1]['statistics']['H']['mean']==5.0


@pytest.mark.parametrize('invalid',['true',1,None])
def test_untrusted_reuse_constraint_requires_a_boolean(invalid):
    value=plan_for(['get_statistics']);value['reuse_only']=invalid
    with pytest.raises(ValueError,match='reuse constraint'):rp.decode_arguments(value)
