"""Fresh selection experiment: frozen questions, actual wire shape, no science."""
import copy,json,runpy,zipfile
from pathlib import Path
import pytest
import agent_core as ac
import native_request_flow as nf

ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_fresh_selection_transport.py'))


class Backend:
    def __init__(self,error=False,interrupt=False):
        self.cache=object();self.received=[];self.resets=0;self.error=error;self.interrupt=interrupt
    def set_cache(self,value):self.cache=value
    def reset(self):self.resets+=1
    def create_chat_completion(self,**kwargs):
        assert self.cache is None
        self.received.append(copy.deepcopy(kwargs))
        if self.interrupt:raise KeyboardInterrupt()
        selected={'tools':['get_statistics'],'answer':'facts'}
        if 'tools' in kwargs:
            if self.error:raise RuntimeError('CONTROLLED TRANSPORT FAILURE')
            message={'content':'','tool_calls':[{'function':{'name':'plan_request','arguments':selected}}]}
        else:message={'content':json.dumps(selected)}
        return {'choices':[{'finish_reason':'stop','message':message}]}


def test_fresh_inputs_keep_exact_old_questions_catalogue_and_historical_provenance():
    corpus=json.loads((ROOT/'tests/fixtures/testing_md_triplets_v2.json').read_text(encoding='utf-8'))
    pairs={row['id']:row for row in corpus['pairs']}
    frozen=json.loads((ROOT/'tests/fixtures/native_selection_schema_5d662d2.json').read_text(encoding='utf-8'))['function']
    cases=PROBE['inputs']();assert len(cases)==6
    for case in cases:
        args=case['arguments'];pair=pairs[case['id']]
        assert case['prompt']==pair[case['wording']]
        assert args['messages']==[{'role':'system','content':frozen['description']},
                                  {'role':'user','content':pair[case['wording']]}]
        assert args['response_format']['schema']==frozen['parameters']
        assert args['temperature']==0 and args['max_tokens']==256
        assert case['historical_reference']==pair['historical']
        assert pair['historical']['answer'] not in json.dumps(args,ensure_ascii=False)
        assert case['input_origin'].startswith('NEW_ISOLATED_CURRENT_REQUEST')


@pytest.mark.parametrize('bad_file',list(PROBE['PINS']))
def test_changed_question_or_catalogue_stops_before_inference(tmp_path,bad_file,monkeypatch):
    for name in PROBE['PINS']:
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    (tmp_path/bad_file).write_text('{}',encoding='utf-8')
    backend=Backend();original=PROBE['inputs']
    monkeypatch.setitem(PROBE['run'].__globals__,'inputs',lambda:original(tmp_path))
    with pytest.raises(ValueError,match='Frozen input changed'):
        PROBE['run'](ac.LlamaBrain(backend),tmp_path/'result')
    assert not backend.received


@pytest.mark.parametrize('error',[False,True])
def test_twelve_selection_calls_use_same_messages_in_both_formats_and_no_handlers(tmp_path,monkeypatch,error):
    def forbidden(*args,**kwargs):pytest.fail('Scientific execution is forbidden in this probe')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    backend=Backend(error);cache=backend.cache;brain=ac.LlamaBrain(backend,temperature=0.17,max_tokens=900,n_ctx=16384)
    result=PROBE['run'](brain,tmp_path);report=result['report']
    assert len(backend.received)==12 and backend.resets==24 and backend.cache is cache
    assert report['input_origin']=='NEW_EXPERIMENT_NOT_HISTORICAL_REPLAY'
    assert report['scientific_tools_executed']==0 and report['release']=='NOT_ACCEPTED'
    assert report['inference_calls']==12 and report['model_parameters_unchanged'] and not report['source_files_changed']
    assert sum(t['status']=='ERROR' for row in report['cases'] for t in row['runs'])==(6 if error else 0)
    for a,b in zip(backend.received[::2],backend.received[1::2]):
        assert a['messages']==b['messages']
        assert a['temperature']==b['temperature']==0 and a['max_tokens']==b['max_tokens']==256
        assert b['tools'][0]['function']['parameters']==a['response_format']['schema']
    with zipfile.ZipFile(result['archive']) as archive:
        saved=json.loads(archive.read('report.json'))
        assert saved['inference_calls']==12 and saved['input_origin'].startswith('NEW_')


def test_interruption_restores_backend_and_saves_honest_partial_archive(tmp_path):
    backend=Backend(interrupt=True);cache=backend.cache
    with pytest.raises(KeyboardInterrupt):PROBE['run'](ac.LlamaBrain(backend),tmp_path)
    assert backend.cache is cache and backend.resets==2
    archive=next(tmp_path.glob('fresh_selection_*.zip'))
    with zipfile.ZipFile(archive) as z:report=json.loads(z.read('report.json'))
    assert report['status']=='INTERRUPTED_OR_ABORTED' and report['inference_calls']==1
    assert report['release']=='NOT_ACCEPTED' and report['model_parameters_unchanged']
