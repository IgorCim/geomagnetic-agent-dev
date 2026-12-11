"""Result contracts using real handlers/files; controlled replies do not prove language understanding."""
import copy
import json
from pathlib import Path
import runpy
import zipfile
import pytest
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend, response, tool, store

ROOT=Path(__file__).parent
CORPUS=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))['corpus']()


def select(outputs, tools):
    goals={'chart':'plot_components','statistics':'get_statistics','archive':'export_project',
           'calculation':'calculate_derived_components','table':'fetch_many','validation':'evaluate_custom_formula','project':'create_project'}
    required=[goals[k] for k in outputs if k in goals]
    names=list(dict.fromkeys(tools+required))
    return response(calls=[tool('plan_request',action='execute',work=[{'tool':t,'required':t in required} for t in names])])


@pytest.mark.parametrize('wording',['original','natural'])
@pytest.mark.parametrize('repair',[False,True])
def test_historical_h_plot_and_natural_equivalent_cannot_be_completed_by_derived_helper(store,wording,repair):
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-14')
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H','D','I']},store)
    derive=response(calls=[tool('calculate_derived_components',df_descriptor='derived:irt:2024-09-10',components=['H'])])
    replies=[select(['chart'],['calculate_derived_components']),derive,response('Готово.')]
    if repair:
        replies += [response(calls=[tool('plot_components',df_descriptor='derived:irt:2024-09-10',components=['H'])]),response('Готово.')]
    else:
        replies += [response('Готово.'),response('Готово.')]
    backend=Backend(replies)
    result=ac.run_agent(pair[wording],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] is repair,result
    assert result['request_plan']['outputs']==['chart']
    assert any('построить запрошенный график' in str(r['messages']) for r in backend.requests)
    assert 'plot_components' in result['request_plan']['available']
    if repair:
        assert len(result['plots'])==1 and Path(result['plots'][0]).is_file()
    else:
        assert result['error']=='request_incomplete' and not result['plots']
    assert all(c['tool']!='plan_request' for c in result['tool_calls'])


@pytest.mark.parametrize('missing_kind',['statistics','chart'])
def test_two_requested_outputs_require_two_receipts(store,missing_kind):
    calls={'statistics':tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['X']),
           'chart':tool('plot_components',df_descriptor='raw:irt:2024-09-10',components=['X'])}
    present=next(v for k,v in calls.items() if k!=missing_kind)
    backend=Backend([select(['statistics','chart'],['get_statistics','plot_components']),response(calls=[present]),
                     response('Готово.'),response('Готово.'),response('Готово.')])
    result=ac.run_agent('Нужны сводные числа и изображение измерений X; данные оставь прежние.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and result['error']=='request_incomplete'
    assert missing_kind in result['request_plan']['outputs']
    assert not any(c['tool']=='plan_request' for c in result['tool_calls'])


@pytest.mark.parametrize('wording',['original','natural'])
def test_historical_archive_and_natural_equivalent_recover_after_bad_handle_paths(store,monkeypatch,tmp_path,wording):
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-05')
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    store.workspace.create('qa_tools_round2')
    for station in ('irt','bou'):
        assert store.workspace.save(station,'2024-09-10',store.get('raw:irt:2024-09-10').copy())['ok']
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)
    payload,_=ac.HANDLERS['plot_components']({'df_descriptor':'derived:irt:2024-09-10','components':['H']},store)
    assert not ac.is_error(payload)
    args={'name':'qa_tools_round2','archive_name':'qa_report','sort_by':['date','station']}
    backend=Backend([select(['archive'],['export_project']),
        response(calls=[tool('export_project',**args,folders={'Stations':['raw:irt:2024-09-10','raw:bou:2024-09-10']})]),
        response('Готово.'),
        response(calls=[tool('export_project',**args,folders={'Stations':['irt','bou']})]),response('Готово.')])
    result=ac.run_agent(pair[wording],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert result['tool_calls'][0]['error']=='empty_export_folder'
    assert 'irt/2024-09-10/raw.csv' in result['tool_calls'][0]['hint']
    assert 'not table handles' in result['tool_calls'][0]['hint']
    assert len(result['tool_calls'])==2 and len(list((tmp_path/'exports').glob('*.zip')))==1
    criteria=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
    errors,details=criteria['inspect_project_archive'](result,pair['expected'])
    assert not errors,errors
    assert details['graphs'] and 'qa_report.zip' in result['text']


def test_output_contract_cannot_be_discarded_by_discovery_or_mutated_by_call_arguments(store):
    flow=nf.Flow(nf.prepare_contract('Покажи кривую.',store),store)
    args={'action': 'execute', 'work': [{'tool': 'plot_components', 'required': True}, {'tool': 'calculate_derived_components', 'required': False}]}
    flow.select(args,ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    args['work'].clear()
    with pytest.raises(ValueError,match='cannot change'):
        flow.select({'action': 'execute', 'work': [{'tool': 'calculate_derived_components', 'required': True}]},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    flow.add('calculate_baseline',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.outputs==('chart',) and flow.contract.requested_outputs==('chart',)
    assert flow.contract.wants_plot


def test_result_contract_rejects_missing_artifact_and_old_table_without_current_receipt(store,tmp_path):
    request=nf.prepare_contract('Используй измерения.',store)
    request.requested_outputs=('table','archive','calculation')
    assert len(request.missing([],store))==3
    fake={'ok':True,'tool':'export_project','export_result':{'path':str(tmp_path/'not-there.zip')}}
    assert len(request.missing([fake],store))==3
    path=tmp_path/'text.zip';path.write_text('This is not a zip')
    fake['export_result']['path']=str(path)
    assert len(request.missing([fake],store))==3
    assert 'получить запрошенный результат: calculation' in request.missing([{'ok':True,'tool':'get_statistics','statistics':{'X':{'median':1}}}],store)


@pytest.mark.parametrize('action',['explain','plan'])
def test_outputs_in_discussion_are_not_execution_obligations(store,action):
    backend=Backend([response(calls=[tool('plan_request',action=action,work=[{'tool':'plot_components','required':False},{'tool':'export_project','required':False}])]),response('Обсудим способы представления.')])
    result=ac.run_agent('Какие способы представления результатов можно выбрать? Пока ничего не делай.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and not result['tool_calls'] and not result['plots']
    assert result['request_plan']['available']==[]


@pytest.mark.parametrize('outputs',[['validation'],['validation','text']])
def test_expected_expression_refusal_is_validation_with_actual_reason(store,outputs):
    backend=Backend([select(outputs,['evaluate_custom_formula']),response(calls=[tool('evaluate_custom_formula',df_descriptor='raw:irt:2024-09-10',formula='X.__class__')]),response('Завершено.')])
    result=ac.run_agent('Проверь выражение X.__class__ на имеющейся таблице raw:irt:2024-09-10 и объясни отказ.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    event=result['tool_calls'][0]
    assert event['executed'] and event['error']=='formula_parse_error'
    assert 'Attribute' in result['text'] or 'attribute' in result['text']
    assert not result['plots']


def test_route_failure_cannot_count_as_a_validation(store):
    request=nf.prepare_contract('Проверь выражение.',store)
    request.requested_outputs=('validation',)
    for error in ('request_mismatch','unknown_frame','tool_exception','tool_not_available'):
        assert request.missing([{'tool':'evaluate_custom_formula','ok':False,'executed':True,'error':error}],store)


def test_export_repair_inventory_is_project_relative_bounded_and_session_local(store):
    store.workspace.create('public')
    store.workspace.save('irt','2024-09-10',store.get('raw:irt:2024-09-10'))
    other=ac.projects.Workspace(root=store.workspace.root.parent/'another_session')
    other.create('secret_project')
    (other.root/'secret_project'/'private_filename.txt').write_text('secret')
    result,_=ac.HANDLERS['export_project']({'name':'public','folders':{'Stations':['raw:irt:2024-09-10']}},store)
    assert result['error']=='empty_export_folder'
    assert 'irt/2024-09-10/raw.csv' in result['project_paths']
    assert len(json.dumps(result['project_paths'],ensure_ascii=False))<=1600
    assert all(not Path(p).is_absolute() for p in result['project_paths'])
    assert 'private_filename' not in str(result) and str(other.root) not in str(result)


def test_multitool_envelope_couples_each_name_to_unchanged_arguments_and_stays_bounded(store):
    import jsonschema
    flow=nf.Flow(nf.prepare_contract('Нужна сводка и картинка.',store),store)
    schemas,_=flow.select({'action': 'execute', 'work': [{'tool': 'get_statistics', 'required': True}, {'tool': 'plot_components', 'required': True}]},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    saved=copy.deepcopy(schemas)
    schema=nf.operation_response_format(None,schemas)['schema']
    jsonschema.validate({'name':'get_statistics','arguments':{'df_descriptor':'raw:irt:2024-09-10','components':['X']}},schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({'name':'get_statistics','arguments':{'station_code':'IRT','start_date':'2024-09-10'}},schema)
    assert schemas==saved and ac.prompt_budget(ac.SYSTEM_PROMPT,schemas)['est_tokens']<=4000
    assert all(v['properties']['name']['const']!='plan_request' for v in schema['oneOf'])
