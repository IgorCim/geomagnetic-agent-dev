"""Grounded work, literal labels and catalogue identity; no real-model acceptance."""
from pathlib import Path
import json,runpy
import pytest
import agent_core as ac
import native_request_flow as nf
from request_bindings import station_name_matches,unquoted_folder_prefixes
from test_native_protocol_regressions import Backend,response,tool,store
ROOT=Path(__file__).parent
CORPUS=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))['corpus']()
CATALOGUE={'IRT':('Irkutsk, Russia',52.17,104.45),'BOU':('Boulder, USA',40.14,-105.23),
           'ABG':('Alibag, India',18.638,72.872),'API':('Apia, Samoa',-13.8,-171.8)}


def choice(goal,helpers=()):
    return response(calls=[tool('plan_request',action='execute',work=[{'tool':goal,'required':True}]+[{'tool':t,'required':False} for t in helpers])])


@pytest.mark.parametrize('wording',['original','natural'])
def test_grouping_completes_without_an_invented_chart_and_preserves_model(store,monkeypatch,wording):
    monkeypatch.setattr(ac.loader,'get_available_stations',lambda:CATALOGUE)
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-18')
    backend=Backend([choice('group_stations_by_mlt'),response(calls=[tool('group_stations_by_mlt',stations=['IRT','BOU','ABG'],timestamp='2024-09-10T12:00:00Z',bin_hours=3)]),response('Готово.')])
    result=ac.run_agent(pair[wording],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert not result['plots'] and 'plot_components' not in result['request_plan']['available']
    assert result['request_plan']['required_tools']==['group_stations_by_mlt']
    assert 'tilted_dipole' in result['text'] and 'ABG:' in result['text']
    assert 'не полностью' not in result['text'] and 'запрошенный график' not in result['text']


@pytest.mark.parametrize('wording',['original','natural'])
def test_drawn_h_completes_without_a_required_derived_helper(store,wording):
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-14')
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)
    backend=Backend([choice('plot_components',['calculate_derived_components']),response(calls=[tool('plot_components',df_descriptor='derived:irt:2024-09-10',components=['H'])]),response('Готово.')])
    result=ac.run_agent(pair[wording],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and len(result['plots'])==1
    assert [c['tool'] for c in result['tool_calls']]==['plot_components']
    assert result['request_plan']['required_tools']==['plot_components']


@pytest.mark.parametrize('work',[
    [],[{'tool':'get_statistics','required':False}],
    [{'tool':'get_statistics','required':'true'}],
    [{'tool':'invented','required':True}],
    [{'tool':'get_statistics','required':True}]*2])
def test_invalid_work_cannot_execute(store,work):
    backend=Backend([response(calls=[tool('plan_request',action='execute',work=work)])])
    result=ac.run_agent('Нужна статистика.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and len(backend.requests)==1 and not result['tool_calls']


def test_old_conflicting_output_packet_is_not_accepted_by_live_protocol(store):
    backend=Backend([response(calls=[tool('plan_request',action='execute',outputs=['chart'],tools=['group_stations_by_mlt'])])])
    result=ac.run_agent('Раздели станции по секторам MLT.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and result['error']=='capability_selection_failed' and len(backend.requests)==1
    assert set(nf.discovery_schema()['function']['parameters']['properties'])=={'action','work'}


def test_names_are_from_source_catalogue_and_ambiguity_is_not_resolved():
    values=station_name_matches('Иркутск, Боулдер и Алибауг',CATALOGUE)
    assert {r['station_code'] for r in values}=={'IRT','BOU','ABG'}
    assert not station_name_matches('Алибауг',{})
    source={'AAA':('Riverton, Country A',0,0),'BBB':('Riverton, Country B',1,1)}
    assert not station_name_matches('Ривертон',source)
    source.pop('BBB')
    assert station_name_matches('Ривертон',source)[0]['station_code']=='AAA'
    assert not station_name_matches('Создай проект Riverton',source)
    assert not station_name_matches('SME SML SMU GIC MLT',CATALOGUE)


def test_unknown_inferred_station_is_refused_then_correct_call_runs_without_substitution(store,monkeypatch):
    monkeypatch.setattr(ac.loader,'get_available_stations',lambda:CATALOGUE)
    original=ac.HANDLERS['group_stations_by_mlt'];executed=[]
    def recorded(args,session):executed.append(args.copy());return original(args,session)
    monkeypatch.setitem(ac.HANDLERS,'group_stations_by_mlt',recorded)
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-18')
    backend=Backend([choice('group_stations_by_mlt'),response(calls=[tool('group_stations_by_mlt',stations=['IRT','BOU','ALG'],timestamp='2024-09-10T12:00:00Z',bin_hours=3)]),response(calls=[tool('group_stations_by_mlt',stations=['IRT','BOU','ABG'],timestamp='2024-09-10T12:00:00Z',bin_hours=3)]),response('Готово.')])
    result=ac.run_agent(pair['natural'],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert result['tool_calls'][0]['error']=='request_mismatch' and result['tool_calls'][0]['executed'] is False
    assert 'Alibag' in result['tool_calls'][0]['message'] and 'ABG' in result['tool_calls'][0]['message']
    assert len(executed)==1 and executed[0]['stations']==['IRT','BOU','ABG']
    assert 'Не обработана станция ALG' not in result['text']


@pytest.mark.parametrize('code',['ALG','alg'])
def test_literal_unknown_station_is_not_replaced_by_a_name_match(store,monkeypatch,code):
    monkeypatch.setattr(ac.loader,'get_available_stations',lambda:CATALOGUE)
    flow=nf.Flow(nf.prepare_contract('Сгруппируй Иркутск и станцию '+code+' по MLT.',store),store)
    args={'stations':['IRT',code]}
    assert flow.station_argument_error('group_stations_by_mlt',args) is None
    assert args['stations']==['IRT',code]


@pytest.mark.parametrize('label',['Stations','Reports','Результаты','set_42'])
def test_literal_folder_case_is_preserved_without_zip_rewriting(store,label):
    request=nf.prepare_contract('Собери архив. Внутри нужна папка '+label+' с данными.',store)
    assert request.check_call('export_project',{'folders':{label:['irt']}},store) is None
    wrong=label.lower() if label!=label.lower() else label.upper()
    assert request.check_call('export_project',{'folders':{wrong:['irt']}},store)
    assert request.check_call('export_project',{},store)


@pytest.mark.parametrize('query',['Create a folder with data.','В папку с результатами положи графики.','Без папки Reports.','Папка Reports не нужна.'])
def test_descriptions_and_negated_folders_do_not_create_new_names(query):
    assert not unquoted_folder_prefixes(query)


def test_natural_export_retry_preserves_actual_data_charts_and_requested_folder_name(store,monkeypatch,tmp_path):
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    store.workspace.create('qa_tools_round2')
    for code in ('irt','bou'):store.workspace.save(code,'2024-09-10',store.get('raw:irt:2024-09-10').copy())
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)
    ac.HANDLERS['plot_components']({'df_descriptor':'derived:irt:2024-09-10','components':['H']},store)
    pair=next(p for p in CORPUS['pairs'] if p['id']=='TOOL-05')
    args={'name':'qa_tools_round2','archive_name':'qa_report','sort_by':['date','station']}
    backend=Backend([choice('export_project'),response(calls=[tool('export_project',**args,folders={'stations':['irt','bou']})]),response(calls=[tool('export_project',**args,folders={'Stations':['irt','bou']})]),response('Готово.')])
    result=ac.run_agent(pair['natural'],brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert result['tool_calls'][0]['error']=='request_mismatch' and not result['tool_calls'][0]['executed']
    checker=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
    errors,_=checker['inspect_project_archive'](result,pair['expected'])
    assert not errors,errors
    assert len(list((tmp_path/'exports').glob('*.zip')))==1


def test_partial_coordinate_success_is_not_full_completion(store, monkeypatch):
    from chat_session import capture_calculation
    monkeypatch.setattr(ac.loader, 'get_available_stations', lambda: CATALOGUE)
    flow = nf.Flow(nf.prepare_contract('Сгруппируй IRT, BOU и ALG по MLT.', store), store)
    flow.select({'action': 'execute', 'work': [{'tool': 'group_stations_by_mlt', 'required': True}]},
                ac.TOOL_SCHEMAS, ac.SYSTEM_PROMPT, ac.prompt_budget)
    args = {'stations': ['IRT', 'BOU', 'ALG'], 'timestamp': '2024-09-10T12:00:00Z', 'bin_hours': 3}
    payload, _ = ac.HANDLERS['group_stations_by_mlt'](args, store)
    entry = {'tool': 'group_stations_by_mlt', 'ok': True, 'arguments': args}
    capture_calculation(entry, entry['tool'], payload)
    assert payload['partial'] and len(payload['stations_mlt']) == 2
    assert flow.contract.missing([entry], store)
    assert 'Не обработана станция ALG' in flow.contract.facts([entry], store)
    complete, _ = ac.HANDLERS['group_stations_by_mlt']({**args, 'stations': ['IRT', 'BOU', 'ABG']}, store)
    capture_calculation(entry, entry['tool'], complete)
    assert not flow.contract.missing([entry], store)

def test_valid_catalogue_code_cannot_replace_a_named_group_member(store, monkeypatch):
    monkeypatch.setattr(ac.loader, 'get_available_stations', lambda: CATALOGUE)
    flow = nf.Flow(nf.prepare_contract('Group Boulder and Irkutsk by MLT.', store), store)
    check = lambda codes: flow.station_argument_error('group_stations_by_mlt', {'stations': codes})
    assert check(['API', 'IRT'])
    assert check(['IRT', 'BOU']) is None

def test_group_rejects_the_two_valid_substitutions_from_live_run(store, monkeypatch):
    catalogue = dict(CATALOGUE, BOX=('Borok', 58, 38), ARS=('Arti', 56, 58))
    monkeypatch.setattr(ac.loader, 'get_available_stations', lambda: catalogue)
    query = next(pair['natural'] for pair in CORPUS['pairs'] if pair['id'] == 'TOOL-18')
    flow = nf.Flow(nf.prepare_contract(query, store), store)
    assert flow.station_argument_error('group_stations_by_mlt', {'stations': ['IRT', 'BOX', 'ARS']})
    assert flow.station_argument_error('group_stations_by_mlt', {'stations': ['IRT', 'BOU', 'ABG']}) is None
