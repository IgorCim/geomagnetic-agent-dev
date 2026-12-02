"""Controlled transport tests; no weights, services or scientific tool dispatch."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import pytest
import agent_core as ac

ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_native_selection_transport.py'))


def saved_run(tmp_path):
    root=tmp_path/'saved';(root/'model_calls').mkdir(parents=True)
    (root/'report.json').write_text('{"jobs":[]}',encoding='utf-8')
    schema={'type':'object','properties':{'tools':{'type':'array','items':{'type':'string','enum':[
        'fetch_many','group_stations_by_mlt','get_statistics','plot_components']}},
        'answer':{'type':'string','enum':['facts','explanation','plan']}},'required':['tools','answer']}
    i=0
    for case,(phase,expected) in PROBE['TARGETS'].items():
        for wording in ('original','natural'):
            i+=1
            row={'tag':'candidate/'+wording+'/'+phase+'/'+case,'request':{
                'messages':[{'role':'system','content':'UNCHANGED CATALOGUE.\nRegistered immutable fixture definitions.'},
                            {'role':'user','content':'FROZEN INPUT '+case+' '+wording}],
                'response_format':{'type':'json_object','schema':schema},'temperature':0.0,'max_tokens':256},
                'response':{'choices':[{'message':{'content':json.dumps({'tools':sorted(expected),'answer':'facts'})}}]}}
            (root/'model_calls'/('%04d.json'%i)).write_text(json.dumps(row),encoding='utf-8')
    return root


class Backend:
    def __init__(self,error=False):self.cache=object();self.received=[];self.resets=0;self.error=error
    def set_cache(self,value):self.cache=value
    def reset(self):self.resets+=1
    def create_chat_completion(self,**kwargs):
        assert self.cache is None
        self.received.append(copy.deepcopy(kwargs))
        case=kwargs['messages'][1]['content'].split()[2]
        value={'tools':sorted(PROBE['TARGETS'][case][1]),'answer':'facts'}
        if 'tools' in kwargs:
            if self.error:raise RuntimeError('CONTROLLED FUNCTION TRANSPORT FAILURE')
            message={'content':'','tool_calls':[{'function':{'name':'plan_request','arguments':json.dumps(value)}}]}
        else:message={'content':json.dumps(value)}
        return {'choices':[{'message':message,'finish_reason':'stop'}]}


def test_alternative_changes_only_the_transport_not_the_actual_messages(tmp_path):
    row=PROBE['load_cases'](saved_run(tmp_path))[0];before=copy.deepcopy(row['arguments'])
    after=PROBE['alternative'](row['arguments'])
    assert row['arguments']==before and after['messages']==before['messages']
    assert after['temperature']==before['temperature'] and after['max_tokens']==before['max_tokens']
    assert after['tools'][0]['function']['parameters']==before['response_format']['schema']
    assert after['tool_choice']['function']['name']=='plan_request'
    assert 'response_format' not in after


@pytest.mark.parametrize('error',[False,True])
def test_probe_preserves_inputs_backend_and_runs_no_science(tmp_path,monkeypatch,error):
    root=saved_run(tmp_path)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'model_calls').glob('*.json')}
    def forbidden(*args,**kwargs):pytest.fail('Scientific tool executed during selection-only probe')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    backend=Backend(error);cache=backend.cache
    result=PROBE['run'](ac.LlamaBrain(backend),root)
    report=result['report']
    assert report['executed_scientific_tools']==0 and report['release']=='NOT_ACCEPTED'
    assert report['model_parameters_unchanged'] and not report['source_files_changed']
    assert len(backend.received)==12 and backend.cache is cache and backend.resets==24
    assert sum(t['status']=='ERROR' for row in report['cases'] for t in row['runs'])==(6 if error else 0)
    assert all(row['runs'][0]['messages_sha256']==row['runs'][1]['messages_sha256'] for row in report['cases'])
    assert all(hashlib.sha256((root/'model_calls'/name).read_bytes()).hexdigest()==sha for name,sha in hashes.items())
    assert Path(result['archive']).is_file()


def test_missing_actual_request_stops_before_model_call(tmp_path):
    root=saved_run(tmp_path);next((root/'model_calls').glob('*.json')).unlink()
    backend=Backend()
    with pytest.raises(ValueError,match='Missing saved'):
        PROBE['run'](ac.LlamaBrain(backend),root)
    assert not backend.received


def test_ambiguous_request_is_not_arbitrarily_selected(tmp_path):
    root=saved_run(tmp_path);row=next((root/'model_calls').glob('*.json')).read_bytes()
    (root/'model_calls'/'9999.json').write_bytes(row)
    with pytest.raises(ValueError,match='Ambiguous saved'):PROBE['load_cases'](root)


@pytest.mark.parametrize('outside',[False,True])
def test_existing_export_inspection_reads_real_manifest_and_preserves_run_boundary(tmp_path,outside):
    import zipfile
    root=tmp_path/'saved';root.mkdir()
    archive=(tmp_path if outside else root)/'actual.zip'
    with zipfile.ZipFile(archive,'w') as bundle:
        bundle.writestr('export_manifest.json',json.dumps({'sort_by':['station','start_date']}))
        bundle.writestr('Stations/irt/2024-09-10/raw.csv','timestamp,X\n2024-09-10,1\n')
    report={'jobs':[{'source':'accepted','wording':'natural','phases':[{'turns':[
        {'id':'TOOL-05','engine_results':[{'result':{'tool_calls':[
            {'ok':True,'export_result':{'path':str(archive)}}]}}]}]}]}]}
    (root/'report.json').write_text(json.dumps(report),encoding='utf-8')
    if outside:
        with pytest.raises(ValueError,match='escapes'):PROBE['inspect_exports'](root)
    else:
        result=PROBE['inspect_exports'](root)
        assert len(result)==1 and result[0]['sort_by']==['station','start_date']
        assert 'Stations/irt/2024-09-10/raw.csv' in result[0]['members']
        assert result[0]['sha256']==hashlib.sha256(archive.read_bytes()).hexdigest()
