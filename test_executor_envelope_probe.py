"""Frozen executor wire controls; controlled replies are not Qwen acceptance."""
from pathlib import Path
import copy,json,runpy,zipfile
import pytest
import agent_core as ac
ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_executor_envelope.py'))


def test_variants_keep_messages_tools_sampling_and_business_schema_frozen():
    fixture=PROBE['corpus']();saved=copy.deepcopy(fixture)
    for case in fixture['cases']:
        modes=dict(PROBE['variants'](case));original=case['request']
        assert modes['named']==original
        assert modes['auto']=={k:v for k,v in original.items() if k!='tool_choice'}
        assert {k:v for k,v in modes['envelope'].items() if k!='response_format'}==modes['auto']
        name=original['tool_choice']['function']['name']
        tool=next(t['function'] for t in original['tools'] if t['function']['name']==name)
        schema=modes['envelope']['response_format']['schema']
        assert schema['properties']['arguments']==tool['parameters']
        assert schema['properties']['name']=={'const':name}
    assert fixture==saved


def test_real_saved_failures_remain_failures_without_repairing_arguments():
    for case in PROBE['corpus']()['cases']:
        result=PROBE['inspect_response'](case['response'],case,ac.parse_tool_calls)
        assert result['requested_project_matches'] is False
        if case['id']=='create_project':assert result['argument_error']=='invalid_json'
        else:assert result['arguments']['name']=='export_project'


class Backend:
    def __init__(self,fail=False,interrupt=False):self.cache=object();self.requests=[];self.resets=0;self.fail=fail;self.interrupt=interrupt
    def set_cache(self,value):self.cache=value
    def reset(self):self.resets+=1
    def create_chat_completion(self,**kwargs):
        assert self.cache is None
        self.requests.append(copy.deepcopy(kwargs))
        if self.interrupt:raise KeyboardInterrupt
        if self.fail and len(self.requests)==2:raise RuntimeError('controlled inference error')
        name=next(t['function']['name'] for t in kwargs['tools'] if t['function']['name']!='plan_request')
        args={'name':'qa_tools_round2'}
        if name=='export_project':args['archive_name']='qa_report.zip'
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'name':name,'arguments':args})}}]}


@pytest.mark.parametrize('fail',[False,True])
def test_all_packets_archived_and_cache_restored_on_success_or_inference_error(tmp_path,monkeypatch,fail):
    def forbidden(*a,**k):pytest.fail('A diagnostic executed a scientific handler')
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,forbidden)
    backend=Backend(fail=fail);cache=backend.cache
    result=PROBE['run_backend'](backend,ac.parse_tool_calls,tmp_path/'run',PROBE['corpus']())
    assert len(backend.requests)==6 and backend.resets==12 and backend.cache is cache
    report=result['report']
    assert report['status']==('INFERENCE_ERROR' if fail else 'RECORDED')
    assert report['live_task_acceptance']=='NOT_EVALUATED' and report['external_cache_unchanged']
    with zipfile.ZipFile(result['archive']) as bundle:
        assert bundle.testzip() is None and len(bundle.namelist())==7
        assert json.loads(bundle.read('01_named.json'))['request']==PROBE['corpus']()['cases'][0]['request']


def test_interrupt_preserves_partial_evidence_and_restores_cache(tmp_path):
    backend=Backend(interrupt=True);cache=backend.cache
    with pytest.raises(KeyboardInterrupt):PROBE['run_backend'](backend,ac.parse_tool_calls,tmp_path/'run',PROBE['corpus']())
    assert backend.cache is cache and backend.resets==2
    assert json.loads((tmp_path/'run/report.json').read_text(encoding='utf-8'))['status']=='INTERRUPTED'
    with zipfile.ZipFile(tmp_path/'run.zip') as bundle:assert set(bundle.namelist())=={'report.json','01_named.json'}


@pytest.mark.parametrize('index',[0,1])
def test_actual_llama_chat_renderer_preserves_prompt_but_changes_argument_boundary(index):
    llama_cpp=pytest.importorskip('llama_cpp')
    if llama_cpp.__version__!='0.3.35':pytest.skip('Exact installed renderer version required')
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    from llama_cpp import LlamaGrammar
    fixture=PROBE['corpus']();case=fixture['cases'][index]
    formatter=Jinja2ChatFormatter(fixture['backend_metadata']['chat_template'],eos_token='<|im_end|>',bos_token='')
    handler=formatter.to_chat_handler();prompts=[]
    class Completion:
        verbose=False
        def __init__(self,text):self.text=text;self.grammar=None
        def tokenize(self,value,**kw):prompts.append(value);return list(value)
        def create_completion(self,**kw):
            self.grammar=kw.get('grammar')
            return {'id':'controlled','created':0,'model':'NO WEIGHTS','choices':[{'text':self.text,'finish_reason':'stop','index':0,'logprobs':None}],'usage':{'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}}
    name=case['request']['tool_choice']['function']['name'];args={'name':'qa_tools_round2'}
    if name=='export_project':args['archive_name']='qa_report.zip'
    envelope={'name':name,'arguments':args}
    for mode,kwargs in PROBE['variants'](case):
        # Controlled output follows the declared boundary, not a model-quality claim.
        text=json.dumps(args) if mode=='named' else (json.dumps(envelope) if mode=='envelope' else '<tool_call>'+json.dumps(envelope)+'</tool_call>')
        completion=Completion(text);response=handler(llama=completion,**kwargs)
        calls,_=ac.parse_tool_calls(response['choices'][0]['message'],debug=False)
        assert len(calls)==1 and calls[0]['name']==name and calls[0]['arguments']==args
        if mode=='named':
            spec=next(t['function'] for t in kwargs['tools'] if t['function']['name']==name)
            assert completion.grammar._grammar==LlamaGrammar.from_json_schema(json.dumps(spec['parameters']))._grammar
        elif mode=='auto':assert completion.grammar is None
        else:assert completion.grammar._grammar==LlamaGrammar.from_json_schema(json.dumps(kwargs['response_format']['schema']))._grammar
    assert prompts[0]==prompts[1]==prompts[2]


def test_console_omits_large_argument_values_without_losing_saved_report_values():
    row={'case':'fixture','arguments':{'name':'x'*9000},'inference_error':'y'*9000}
    shown=PROBE['console_observation'](row)
    assert len(shown)<700 and 'arguments_saved' in shown
    assert len(row['arguments']['name'])==9000 and len(row['inference_error'])==9000
