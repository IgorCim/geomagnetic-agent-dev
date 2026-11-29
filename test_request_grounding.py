"""Actual ab8aa2a failures: unsupported restrictions and composite side effects."""
import json
from pathlib import Path
import pytest
import agent_core as ac
import request_planner as rp
from chat_session import Request
from test_request_planner import seed
from test_structured_request_planner import wire,Backend

ROOT=Path(__file__).parent
RECORDED=json.loads((ROOT/'tests/fixtures/planner_grounding_ab8aa2a.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('row',RECORDED['cases'],ids=lambda r:r['id'])
def test_actual_ungrounded_boolean_cannot_block_execution_or_start_a_loop(row,monkeypatch):
    assert row['plan']['reuse_only'] is True
    raw=json.loads(row['plan']['raw_response'])
    for name in ac.HANDLERS:
        monkeypatch.setitem(ac.HANDLERS,name,lambda *_:pytest.fail('invalid plan must execute no scientific tool'))
    result=ac.run_agent(row['prompt'],brain=ac.LlamaBrain(Backend(raw)),verbose=False)
    assert result['stop_reason']=='request_planning_failed'
    assert not result['tool_calls']
    assert result['request_plan']['detail']=='reuse restriction has no request quote'


@pytest.mark.parametrize('quote',[
    'Повторно ничего не скачивай', 'Повторная загрузка не нужна', 'Используй только уже загруженные измерения'])
def test_literal_current_constraint_survives_without_a_synonym_router(quote):
    query='Нужна статистика Y IRT за 2024-09-10. '+quote+'.'
    value=wire('compute','facts',['get_statistics'],stations=['IRT'],dates=['2024-09-10'])
    value['reuse_quote']=quote
    plan=rp.validate(rp.decode_arguments(value),query,'')
    request=Request(query);request.apply_intent(plan)
    assert request.no_fetch and plan['reuse_only']


@pytest.mark.parametrize('query,context,quote',[
 ('Загрузи IRT за 2024-09-10.','Раньше: Не загружай данные.','Не загружай данные'),
 ('Оцени текст: «Не загружай данные».','','Не загружай данные'),
 ('Загрузи IRT за 2024-09-10.','','только готовые данные'),
])
def test_other_turns_quoted_claims_and_invented_words_cannot_create_constraints(query,context,quote):
    value=wire('compute','facts',['get_statistics']);value['reuse_quote']=quote
    with pytest.raises(ValueError,match='current operational request'):rp.validate(rp.decode_arguments(value),query,context)


def test_fresh_positive_request_does_not_gain_a_reuse_restriction():
    value=wire('compute','facts',['fetch_observatory_data','get_statistics','plot_components'],stations=['IRT'],dates=['2024-09-10'])
    plan=rp.validate(rp.decode_arguments(value),'Возьми IRT за 2024-09-10: статистика H и график.','')
    request=Request('Новый запрос.');request.apply_intent(plan)
    assert not request.no_fetch and not plan['reuse_only']


@pytest.mark.parametrize('name,args',[
 ('calculate_eej_index',dict(equatorial_station='IRT',reference_station='ABG',start_date='2024-09-12')),
 ('process_matrix_batch',dict(matrix_path='anything.json')),
 ('plot_overlay',dict(stations=['IRT','BOU'],dates=['2024-09-12'],component='H')),
])
def test_composite_handlers_cannot_download_after_a_reuse_only_request(name,args,monkeypatch):
    store=ac.FrameStore()
    monkeypatch.setattr(ac.loader,'fetch_observatory_data',lambda **_:pytest.fail('network must not be reached'))
    request=Request('Без загрузки.',no_fetch=True)
    result=ac.run_agent('Без загрузки.',brain=ac.ScriptedBrain([
        {'content':'','tool_calls':[{'function':{'name':name,'arguments':json.dumps(args)}}]}, {'content':'Нет готовых данных.'}]),
        store=store,contract=request,tools=[s for s in ac.TOOL_SCHEMAS if s['function']['name']==name],verbose=False)
    assert result['tool_calls'][0]['executed'] is False
    assert result['tool_calls'][0]['error']=='request_mismatch'
    assert not store.names()


def test_overlay_can_reuse_existing_tables_without_downloading():
    store=ac.FrameStore();seed(store);seed(store,station='bou')
    request=Request('Готовые данные.',no_fetch=True)
    args=dict(stations=['IRT','BOU'],dates=['2024-09-10'],component='X')
    assert request.check_call('plot_overlay',args,store) is None


@pytest.mark.parametrize('name,args',[
 ('calculate_eej_index',dict(equatorial_station='IRT',reference_station='ABG',start_date='2024-09-12')),
 ('plot_overlay',dict(stations=['IRT','ABG'],dates=['2024-09-12'])),
 ('fetch_many',dict(stations=['IRT','ABG'],start_date='2024-09-12')),
])
def test_composite_station_arguments_do_not_bypass_request_identity(name,args):
    query='IRT за 2024-09-12.'
    plan=rp.validate(rp.decode_arguments(wire('compute','facts',[name],stations=['IRT'],dates=['2024-09-12'])),query,'')
    request=Request(query);request.apply_intent(plan)
    assert 'Станция' in request.check_call(name,args,ac.FrameStore())


def test_composite_days_and_ranges_have_the_same_boundaries_as_direct_fetches():
    value=wire('compute','facts',['fetch_many'],stations=['IRT'],dates=['2024-09-10','2024-09-12'])
    plan=rp.validate(rp.decode_arguments(value),'IRT 2024-09-10 и 2024-09-12.','')
    request=Request('Проверка.');request.apply_intent(plan)
    args=dict(stations=['IRT'],start_date='2024-09-10',end_date='2024-09-12')
    assert request.check_call('fetch_many',args,ac.FrameStore())
    plan['date_scope']='range';request.apply_intent(plan)
    assert request.check_call('fetch_many',args,ac.FrameStore()) is None


def test_probe_keeps_original_prompts_and_distinguishes_missing_outputs_from_valid_json():
    import runpy
    tool=runpy.run_path(str(ROOT/'tools/probe_request_grounding.py'))
    inputs=tool['cases'](ROOT)
    assert len(inputs)==7
    first=inputs[0]
    row=next(r for r in RECORDED['cases'] if r['id']=='LANG-01')
    assert first['prompt']==row['prompt']
    assert tool['assess'](first,row['plan'])['status']=='FAIL'
    correct=dict(status='ok',mode='execute',stations=['irt'],dates=['2024-09-10'],reuse_only=False,
                 required_operations=['get_statistics','plot_components'],tools=['get_statistics','plot_components'],required_metrics=[])
    assert tool['assess'](first,correct)['status']=='PASS'
    correct['required_operations']=['get_statistics']
    assert tool['assess'](first,correct)['status']=='FAIL'


def test_probe_rejects_stale_download_permission_and_text_tasks_with_operations():
    import runpy
    tool=runpy.run_path(str(ROOT/'tools/probe_request_grounding.py'))
    inputs=tool['cases'](ROOT)
    text=next(c for c in inputs if c['id']=='ADVISOR-01')
    bad=dict(status='ok',mode='plan',reuse_only=True,tools=['fetch_observatory_data'],metrics=[],required_operations=[])
    assert tool['assess'](text,bad)['status']=='FAIL'
    first=inputs[0];bad.update(mode='execute',stations=['irt'],dates=['2024-09-10'],required_operations=first['required'])
    assert tool['assess'](first,bad)['status']=='FAIL'


def test_probe_does_not_mislabel_a_compatible_execution_plan_due_only_to_answer_style():
    import runpy
    tool=runpy.run_path(str(ROOT/'tools/probe_request_grounding.py'))
    case=tool['cases'](ROOT)[0]
    plan=dict(status='ok',mode='analyze',stations=['irt'],dates=['2024-09-10'],reuse_only=False,
              required_operations=['get_statistics','plot_components'],tools=['get_statistics','plot_components'],required_metrics=[])
    result=tool['assess'](case,plan)
    assert result['status']=='PASS' and result['warnings']
    plan['mode']='explain'
    assert tool['assess'](case,plan)['status']=='FAIL'


def test_probe_preserves_a_possible_alternative_method_without_claiming_final_success():
    import runpy
    tool=runpy.run_path(str(ROOT/'tools/probe_request_grounding.py'))
    case=next(c for c in tool['cases'](ROOT) if c['id']=='LANG-03')
    plan=dict(status='ok',mode='execute',stations=['irt','bou'],dates=['2024-09-10'],reuse_only=False,
              required_operations=['calculate_baseline'],tools=['calculate_baseline'],required_metrics=[])
    result=tool['assess'](case,plan)
    assert result['status']=='PASS' and 'missing counts' in result['warnings'][0]
    plan['required_operations']=[]
    assert tool['assess'](case,plan)['status']=='FAIL'
