"""Measured full-call transport, real project/ZIP execution and legacy invariants."""
from pathlib import Path
import copy,json,runpy,zipfile
import pytest
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend,response,tool,store
ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_executor_envelope.py'))


def decision(name):return response(calls=[tool('plan_request',tools=[name],action='execute',outputs=[{'create_project':'project','export_project':'archive'}[name]])])
def envelope(tool_name,**args):return response(json.dumps({'name':tool_name,'arguments':args},ensure_ascii=False))


@pytest.mark.parametrize('index',[0,1])
def test_production_kwargs_equal_the_real_measured_envelope_variant(index):
    case=PROBE['corpus']()['cases'][index];request=case['request'];name=request['tool_choice']['function']['name']
    backend=Backend([envelope(name,name='qa_tools_round2')])
    brain=ac.LlamaBrain(backend,max_tokens=request['max_tokens'],temperature=request['temperature'])
    call_format=nf.operation_response_format(name,request['tools'])
    reply=brain.chat(request['messages'],request['tools'],response_format=call_format)
    expected=dict(PROBE['variants'](case))['envelope']
    assert backend.requests==[expected]
    calls,_=ac.parse_tool_calls(reply,debug=False)
    assert calls[0]['name']==name and calls[0]['arguments']['name']=='qa_tools_round2'


def test_actual_create_project_preserves_user_name_through_bare_call_envelope(store):
    backend=Backend([decision('create_project'),envelope('create_project',name='qa_tools_round2'),response('done')])
    result=ac.run_agent('Создай проект qa_tools_round2. Укажи фактическое имя каталога и путь внутри корня проектов.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    assert store.workspace.project=='qa_tools_round2'
    assert (store.workspace.root/'qa_tools_round2').is_dir()
    assert len(result['tool_calls'])==1 and result['tool_calls'][0]['ok']
    assert result['tool_calls'][0]['arguments']=={'name':'qa_tools_round2'}


def test_actual_envelope_export_meets_historical_project_archive_contract_without_dot_zip(store,monkeypatch,tmp_path):
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    assert store.workspace.create('qa_tools_round2')['ok']
    raw=store.get('raw:irt:2024-09-10')
    for station in ('irt','bou'):assert store.workspace.save(station,'2024-09-10',raw.copy())['ok']
    derived,_=ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H']},store)
    assert derived.get('ok',True)
    plot,_=ac.HANDLERS['plot_components']({'df_descriptor':'derived:irt:2024-09-10','components':['H']},store)
    assert plot.get('ok',True)
    args={'name':'qa_tools_round2','archive_name':'qa_report','folders':{'Stations':['irt','bou']},'sort_by':['date','station'],'include_index':True}
    backend=Backend([decision('export_project'),envelope('export_project',**args),response('done')])
    query='Экспортируй проект qa_tools_round2 в архив qa_report.zip. Внутри создай папку Stations для irt и bou, сортировка date,station. Укажи фактический путь архива.'
    result=ac.run_agent(query,brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    receipt=result['tool_calls'][0]['export_result']
    assert receipt['filename']=='qa_report.zip' and Path(receipt['path']).is_file()
    with zipfile.ZipFile(receipt['path']) as bundle:assert bundle.testzip() is None
    criteria=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
    expected=next(p['expected'] for p in criteria['corpus']()['pairs'] if p['id']=='TOOL-05')
    errors,details=criteria['inspect_project_archive'](result,expected)
    assert not errors,errors
    assert details['graphs'] and 'qa_report.zip' in result['text']


def test_diagnostic_archive_match_uses_existing_export_name_normalization():
    case=PROBE['corpus']()['cases'][1]
    response_value={'choices':[{'finish_reason':'stop','message':envelope('export_project',name='qa_tools_round2',archive_name='qa_report')['choices'][0]['message']}]}
    observed=PROBE['inspect_response'](response_value,case,ac.parse_tool_calls)
    assert observed['requested_archive_matches'] is True and observed['requested_archive_matches_raw'] is False


def test_old_chat_call_does_not_acquire_any_new_wire_arguments():
    backend=Backend([response('original unchanged')]);brain=ac.LlamaBrain(backend,max_tokens=83,temperature=.17)
    messages=[{'role':'user','content':'original input'}]
    brain.chat(messages,[])
    assert backend.requests==[{'messages':messages,'tools':[],'temperature':.17,'max_tokens':83}]


def test_envelope_contains_registered_function_schema_without_business_value_constraints():
    schema=next(s for s in ac.TOOL_SCHEMAS if s['function']['name']=='create_project');saved=copy.deepcopy(schema)
    result=nf.operation_response_format('create_project',[schema])
    assert result['schema']['properties']['arguments']==schema['function']['parameters']
    result['schema']['properties']['arguments']['properties']['name']['description']='fixture mutation'
    assert schema==saved
    with pytest.raises(ValueError):nf.operation_response_format('create_project',[schema,schema])
    with pytest.raises(ValueError):nf.operation_response_format('invented',[])
    with pytest.raises(ValueError):nf.operation_response_format('plan_request',[nf.discovery_schema()])
