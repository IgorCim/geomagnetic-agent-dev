"""Controlled public probe boundary; all inference replies are fixtures."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import copy,io,json,runpy,tempfile,types,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import agent_core as ac
probe=runpy.run_path(str(ROOT/'tools/probe_executor_envelope.py'));fixture=probe['corpus']()
class Backend:
    def __init__(self):self.cache=object();self.metadata={'tokenizer.chat_template':fixture['backend_metadata']['chat_template']};self.requests=[]
    def reset(self):pass
    def set_cache(self,value):self.cache=value
    def create_chat_completion(self,**kwargs):
        assert self.cache is None;self.requests.append(copy.deepcopy(kwargs))
        name=next(t['function']['name'] for t in kwargs['tools'] if t['function']['name']!='plan_request')
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'name':name,'arguments':{'name':'qa_tools_round2','archive_name':'qa_report.zip'}})}}]}
checks=[]
for scenario in ('normal','wrong_repository','wrong_template','wrong_version'):
    with tempfile.TemporaryDirectory(prefix='geomag_probe_boundary_') as directory:
        root=Path(directory);sentinel=root/'agent_core.py';sentinel.write_text('# CONTROLLED SOURCE',encoding='utf-8')
        backend=Backend();brain=ac.LlamaBrain(backend);cache=backend.cache
        if scenario=='wrong_template':backend.metadata['tokenizer.chat_template']='OTHER TEMPLATE'
        original=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
        remote='https://github.com/IgorCim/'+('geomagnetic-agent.git' if scenario=='wrong_repository' else 'geomagnetic-agent-dev.git')
        captured=io.StringIO();caught=None
        with patch.object(ac,'__file__',str(sentinel)),patch.dict(sys.modules,{'llama_cpp':types.SimpleNamespace(Llama=Backend)}),patch('subprocess.check_output',return_value=remote+'\n'),patch('importlib.metadata.version',return_value='OTHER' if scenario=='wrong_version' else fixture['backend_metadata']['llama_cpp_python']),redirect_stdout(captured):
            try:result=probe['run'](brain)
            except ValueError as exc:caught=str(exc)
        assert backend.cache is cache and original==(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
        assert sentinel.read_text(encoding='utf-8')=='# CONTROLLED SOURCE'
        if scenario=='normal':
            assert caught is None and len(backend.requests)==6
            copies=list((root/'verification').glob('executor_wire_evidence_*.zip'))
            assert len(copies)==1 and copies[0].read_bytes()==Path(result['archive']).read_bytes()
            assert len(captured.getvalue())<7000
        else:assert caught and not backend.requests
        checks.append({'scenario':scenario,'status':'PASS','real_model_called':False})
report={'scope':'Controlled public-probe guards, ZIP copy and parameter preservation; no live Qwen','checks':checks}
Path(__file__).with_name('boundary_check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
