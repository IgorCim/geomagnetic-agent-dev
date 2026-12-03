"""Selection-role experiment: no prompt expansion or language acceptance claims."""
from pathlib import Path
import copy,json,runpy,zipfile
import pytest
import agent_core as ac
ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_request_boundary.py'))


def case(wording='original',case_id='SETUP-4-TOOL-14'):
    query='Покажи один график из готовой таблицы.'
    request={'messages':[{'role':'system','content':'UNCHANGED CATALOGUE'},{'role':'user','content':'OLD OBSERVATIONS AND GOALS\nНовый запрос:\n'+query}],
        'tools':[{'type':'function','function':{'name':'plan_request','parameters':{'type':'object'}}}],
        'tool_choice':{'type':'function','function':{'name':'plan_request'}},'temperature':0.,'max_tokens':256}
    response={'choices':[{'message':{'content':json.dumps({'name':'plan_request','arguments':{'tools':['plot_components'],'action':'execute','first_tool':'plot_components'}})}}]}
    packet={'tag':'candidate/'+wording+'/tool-05/'+case_id,'request':request,'response':response}
    return {'tag':wording+'/tool-05/'+case_id,'current_request':query,'source_packet':packet}


def test_role_split_preserves_all_existing_text_tools_schema_and_sampling():
    value=case();saved=copy.deepcopy(value);combined,separated=PROBE['variants'](value)
    assert combined[0]=='combined' and separated[0]=='separated'
    old=combined[1];new=separated[1]
    assert {k:v for k,v in old.items() if k!='messages'}=={k:v for k,v in new.items() if k!='messages'}
    assert ''.join(m['content'] for m in old['messages'])==''.join(m['content'] for m in new['messages'])
    assert new['messages'][-1]=={'role':'user','content':value['current_request']}
    assert new['messages'][-2]['role']=='assistant' and value==saved


@pytest.mark.parametrize('bad',['suffix','no_context','wrong_role'])
def test_invalid_or_noncombined_saved_input_is_not_silently_rewritten(bad):
    value=case()
    if bad=='suffix':value['current_request']='ANOTHER QUESTION'
    elif bad=='no_context':value['source_packet']['request']['messages'][-1]['content']=value['current_request']
    else:value['source_packet']['request']['messages'][-1]['role']='assistant'
    with pytest.raises(ValueError):PROBE['variants'](value)


def test_saved_directory_and_zip_are_equal_and_wrong_candidate_is_refused(tmp_path):
    (tmp_path/'model_calls').mkdir();report={'source_snapshots':{'candidate':{'revision':PROBE['EXPECTED']}}}
    (tmp_path/'report.json').write_text(json.dumps(report),encoding='utf-8')
    packet=case()['source_packet'];(tmp_path/'model_calls/0001.json').write_text(json.dumps(packet),encoding='utf-8')
    archive=tmp_path/'evidence.zip'
    with zipfile.ZipFile(archive,'w') as bundle:
        bundle.write(tmp_path/'report.json','report.json');bundle.write(tmp_path/'model_calls/0001.json','model_calls/0001.json')
    assert PROBE['load_source'](tmp_path)==PROBE['load_source'](tmp_path/'absent',archive)==(report,[packet])
    report['source_snapshots']['candidate']['revision']='0'*40
    (tmp_path/'report.json').write_text(json.dumps(report),encoding='utf-8')
    with pytest.raises(ValueError,match='another candidate'):PROBE['load_source'](tmp_path)


def test_audit_reports_failed_preparation_and_preserves_every_case_role():
    value=case();packet=value['source_packet']
    turn={'id':'SETUP-4-TOOL-14','role':'setup','prompt':value['current_request'],'answer':'H calculated',
        'engine_results':[{'result':{'ok':True,'tool_calls':[{'tool':'calculate_derived_components','ok':True,'arguments':{'components':['H']}}]}}],
        'check':{'status':'RECORDED_SETUP'},'artifacts':{'charts':[]}}
    report={'jobs':[{'source':'candidate','wording':'original','phases':[{'id':'tool-05','turns':[turn]}]}]}
    rows,cases=PROBE['audit'](report,[packet],ac.parse_tool_calls)
    assert rows[0]['charts_in_turn']==0 and rows[0]['selected']['tools']==['plot_components']
    assert rows[0]['actual_calls'][0]['tool']=='calculate_derived_components'
    assert cases==[value]


def test_four_selection_replays_never_dispatch_tools_and_restore_cache(tmp_path,monkeypatch):
    def forbidden(*a,**kw):pytest.fail('Selection audit must not run a handler')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    class Backend:
        def __init__(self):self.cache=object();self.requests=[];self.resets=0
        def set_cache(self,value):self.cache=value
        def reset(self):self.resets+=1
        def create_chat_completion(self,**kwargs):
            assert self.cache is None;self.requests.append(copy.deepcopy(kwargs));return case()['source_packet']['response']
    backend=Backend();cache=backend.cache
    rows=PROBE['replay'](backend,ac.parse_tool_calls,[case(),case('natural','TOOL-05')],tmp_path)
    assert len(rows)==len(backend.requests)==4 and backend.resets==8 and backend.cache is cache
    assert all(r['selected']['tools']==['plot_components'] for r in rows)
    assert len(list(tmp_path.glob('*.json')))==4
    assert backend.requests[0]['messages'][0]==backend.requests[1]['messages'][0]


def test_console_preserves_the_request_and_decision_when_many_calls_are_hidden():
    row={'tag':'original/tool-05/TOOL-05','current_request':'USER REQUEST','selected':{'tools':['export_project']},
        'actual_calls':[{'tool':'get_statistics','arguments':{'X':'a'*1000}} for _ in range(25)]}
    result=PROBE['display_audit'](row)
    assert result['current_request']=='USER REQUEST' and result['selected']==row['selected']
    assert result['actual_call_count']==25 and len(result['actual_calls'])==6
    assert len(row['actual_calls'])==25 and len(json.dumps(result))<2000
