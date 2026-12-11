"""Current-turn/reference boundaries and real artifacts, not Qwen language acceptance."""
import copy,json,runpy
from pathlib import Path
import pandas as pd
import pytest
import agent_core as ac
import native_request_flow as nf
from test_native_protocol_regressions import Backend,response,tool,store
ROOT=Path(__file__).parent
CORPUS=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))['corpus']()


def decision(outputs,tools):return response(calls=[tool('plan_request',action='execute',work=[{'tool':t,'required':True} for t in tools])])


@pytest.mark.parametrize('case_id',['TOOL-14','TOOL-05','CONTEXT-19'])
@pytest.mark.parametrize('wording',['original','natural'])
def test_history_changes_cannot_enter_semantic_current_request_or_replace_current_user_turn(store,case_id,wording,monkeypatch,tmp_path):
    pair=next(p for p in CORPUS['pairs'] if p['id']==case_id);query=pair[wording]
    monkeypatch.setattr(ac.projects,'EXPORTS_ROOT',tmp_path/'exports')
    store.workspace.create('qa_tools_round2')
    for station in ('irt','bou'):
        store.workspace.save(station,'2024-09-10',store.get('raw:irt:2024-09-10').copy())
    ac.HANDLERS['calculate_derived_components']({'df_descriptor':'raw:irt:2024-09-10','components':['H','D','I']},store)
    history_variants=['PRIOR TURN: load a table. PRIOR ANSWER: table ready.\n',
                      'PRIOR TURN: propose a plan without execution. PRIOR ANSWER: plan only.\n']
    requests=[]
    for prefix in history_variants:
        operations=([tool('export_project',name='qa_tools_round2',archive_name='qa_report',folders={'Stations':['irt','bou']},sort_by=['date','station'])] if case_id=='TOOL-05' else
            ([tool('get_statistics',df_descriptor='derived:irt:2024-09-10',components=['H'])] if case_id=='CONTEXT-19' else [])+
             [tool('plot_components',df_descriptor='derived:irt:2024-09-10',components=['H'])])
        if case_id=='TOOL-05':
            ac.HANDLERS['plot_components']({'df_descriptor':'derived:irt:2024-09-10','components':['H']},store)
        outputs=['archive'] if case_id=='TOOL-05' else ['statistics','chart'] if case_id=='CONTEXT-19' else ['chart']
        backend=Backend([decision(outputs,[c['function']['name'] for c in operations]),response(calls=operations),response('Готово.')])
        result=ac.run_agent(prefix+query,routing_query=query,brain=ac.LlamaBrain(backend),store=store,verbose=False)
        assert result['ok'],result
        requests.append(backend.requests[0])
        assert backend.requests[0]['messages'][-1]=={'role':'user','content':query}
        assert prefix.strip() not in '\n'.join(m['content'] for m in backend.requests[0]['messages'])
        assert backend.requests[1]['messages'][-1]=={'role':'user','content':query}
        assert json.loads(backend.requests[1]['messages'][1]['content'])['conversation_reference']==prefix
        assert all(m['content']==query for m in backend.requests[1]['messages'] if m['role']=='user')
        if case_id=='TOOL-05':
            criteria=runpy.run_path(str(ROOT/'tools/testing_md_cases.py'))
            errors,_=criteria['inspect_project_archive'](result,pair['expected'])
            assert not errors,errors
        else:assert result['plots'] and Path(result['plots'][0]).is_file()
    assert requests[0]==requests[1]  # actual backend kwargs; fixed state and current request


def test_reference_context_contains_identities_without_old_numbers_tasks_or_secrets(store,monkeypatch):
    monkeypatch.setenv('SUPERMAG_LOGON','PRIVATE_LOGON_MUST_NOT_APPEAR')
    store.conversation.record([{'tool':'get_statistics','ok':True,'resolved_handles':['raw:irt:2024-09-10'],
        'statistics':{'X':{'median':1234567.89,'count':3}},'note':'OLD_TASK_TEXT_MUST_NOT_APPEAR'}],store)
    flow=nf.Flow(nf.prepare_contract('Теперь нарисуй измерения.',store),store)
    value=flow.reference_context()
    assert len(value)<=nf.MAX_REFERENCE_CHARS
    assert 'raw:irt:2024-09-10' in value and 'statistics' in value
    assert all(secret not in value for secret in ('1234567.89','OLD_TASK_TEXT_MUST_NOT_APPEAR','PRIVATE_LOGON_MUST_NOT_APPEAR'))
    assert flow.discovery_messages('Текущая просьба')[-1]=={'role':'user','content':'Текущая просьба'}


def test_project_inventory_is_relative_and_bounded_without_new_method_descriptions(store):
    store.workspace.create('research')
    store.workspace.save('irt','2024-09-10',store.get('raw:irt:2024-09-10'))
    ac.HANDLERS['plot_components']({'df_descriptor':'raw:irt:2024-09-10','components':['X']},store)
    flow=nf.Flow(nf.prepare_contract('Собери результаты.',store),store)
    encoded=flow.context_snapshot();data=json.loads(encoded)
    assert len(encoded)<=nf.MAX_CONTEXT_CHARS
    project=data['current_project']
    assert project['name']=='research' and 'irt/2024-09-10/raw.csv' in project['relative_paths']
    assert any(p.endswith('.html') for p in project['relative_paths'])
    assert all(not Path(p).is_absolute() for p in project['relative_paths'])
    assert flow.execution_messages(ac.SYSTEM_PROMPT,'Текущая просьба','Старая историяТекущая просьба',encoded)[0]['content']==ac.SYSTEM_PROMPT


def test_reference_budget_discloses_only_whole_handle_values(store):
    store.conversation.last_inputs=['raw:irt:2024-09-10']
    for n in range(12):store.put('math:'+'s'*120+str(n)+':2024-09-10',store.get('raw:irt:2024-09-10'))
    flow=nf.Flow(nf.prepare_contract('Покажи последнее.',store),store)
    value=flow.reference_context();data=json.loads(value)
    assert len(value)<=nf.MAX_REFERENCE_CHARS
    assert all(h in store.names() for h in data['available_handles'])
    assert data['last_inputs']==['raw:irt:2024-09-10']


def test_trim_keeps_current_request_and_reference_preamble_during_long_native_execution():
    preamble=[{'role':'system','content':'SYSTEM'},{'role':'assistant','content':'REFERENCE DATA'},{'role':'user','content':'CURRENT REQUEST'}]
    messages=copy.deepcopy(preamble)
    for n in range(7):
        messages.extend([{'role':'assistant','tool_calls':[{'id':str(n)}]},{'role':'tool','content':str(n)}])
    assert ac._trim_history(messages,keep_exchanges=2,preamble_count=len(preamble))==10
    assert messages[:3]==preamble and len(messages)==7
    assert messages[3]['tool_calls'][0]['id']=='5' and messages[-1]['content']=='6'


def test_programmatically_supplied_tables_are_visible_without_invented_observations(store):
    assert not store.conversation.evidence and not store.conversation.recent
    flow=nf.Flow(nf.prepare_contract('Используй готовые измерения.',store),store)
    data=json.loads(flow.context_snapshot())
    assert data['recent_handles']==['raw:irt:2024-09-10']
    assert not data['previous_observations'].get('records')
